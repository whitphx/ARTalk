#!/usr/bin/env python
# Copyright (c) Xuangeng Chu (xg.chu@outlook.com)

"""Per-session streaming pipeline for the streamlit-webrtc demo.

Wires the streaming pieces from Phases 1-3 (``ARTalkStreamer`` →
``CausalSavgolSmoother`` → ``StreamingRenderer`` mesh mode) so that
audio frames pushed in via streamlit-webrtc's ``audio_frame_callback``
flow through to RGB video frames pulled out by
``video_source_callback`` (the callback streamlit-webrtc's
``create_video_source_track`` invokes at the configured fps).

The audio callback returns immediately after enqueueing samples; a
dedicated daemon worker thread drains the queue and runs the heavy
streamer / smoother / renderer chain. This is required because every
4 seconds of audio triggers ~100 frames of mesh rendering, which on
a typical GPU runs for seconds — doing that work inline in the audio
callback would stall streamlit-webrtc's audio path and the browser
would see the session "freeze".

Single-session, single-GPU MVP — see ``docs/realtime.md`` Phase 4.
"""

import fractions
import logging
import math
import os
import queue
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps

import av
import numpy as np
import torch
import torch.profiler

from .metrics import (
    PipelineMetrics,
    current_pipeline_metrics,
    observe_pipeline_duration,
    pipeline_metrics_context,
    pipeline_metrics_scope,
    pipeline_metrics_tags,
)
from .rendering import StreamingRenderer
from .streaming import ARTalkStreamer, CausalSavgolSmoother


logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
FPS = 25
DEFAULT_RENDER_RES = 512
DEFAULT_RENDER_BATCH_SIZE = 8
AUDIO_OUT_PTIME = 0.020
AUDIO_OUT_SAMPLES_PER_FRAME = int(SAMPLE_RATE * AUDIO_OUT_PTIME)
AUDIO_SAMPLES_PER_VIDEO_FRAME = SAMPLE_RATE // FPS
DEFAULT_OUTPUT_AUDIO_PREBUFFER_SECONDS = 1.00
DEFAULT_OUTPUT_SEGMENT_SECONDS = 1.00
# What playback does when the output buffer starves mid-content.
#
# "continuous" emits a silent frame per starved callback and resumes the
# instant one frame's worth of audio exists. Playback stays as close to live
# as the producer allows, at the cost of thrashing when the producer is
# marginal: the buffer oscillates around empty, so speech gets repeated short
# silences and video repeats its last frame across each one.
#
# "rebuffer" instead stops playing until the buffer refills to
# ``output_rebuffer_seconds``, the way a media player does. One pause replaces
# many, and everything rendered is still shown because the media clock only
# advances on real audio — the cost is that playback now trails live by the
# length of the pause, bounded by ``max_added_latency_seconds``.
OUTPUT_UNDERRUN_POLICIES = frozenset({"continuous", "rebuffer"})
DEFAULT_OUTPUT_UNDERRUN_POLICY = "continuous"
DEFAULT_MAX_ADDED_LATENCY_SECONDS = 3.00
# A producer that streams at realtime pace, its silences included, never
# lets the output buffer drain or overfill. The depth it had when playback
# started is kept for the whole session, and every late delivery lowers it
# for good. Neither refill policy can change that depth without an underrun.
# The playout reserve steers it instead, by dropping or repeating 20 ms
# frames inside silence, where neither is audible.
#
# One frame per this many callbacks, so playback runs at most this much
# faster or slower while it steers.
PLAYOUT_RESERVE_STEER_EVERY = 5
# Steering waits this far into a silence, so that it never stretches or cuts
# the pause between two words.
PLAYOUT_RESERVE_SILENCE_BEFORE_S = 0.30
PLAYOUT_RESERVE_SILENCE_AHEAD_FRAMES = 3
# Resampling leaves a faint tail after speech ends, so silence is not exact
# zeros.
PLAYOUT_RESERVE_SILENCE_PEAK = 8
PLAYOUT_RESERVE_TOLERANCE_S = 0.06


def _is_silent(samples: np.ndarray) -> bool:
    # Not np.abs: in int16 it maps -32768, a clipped peak, to itself.
    return bool(
        samples.min() >= -PLAYOUT_RESERVE_SILENCE_PEAK
        and samples.max() <= PLAYOUT_RESERVE_SILENCE_PEAK
    )


# A new "turn" starts when real (non-filler) audio arrives after this long
# without any. Matches the silence pump's idle threshold so filler injection
# and turn boundaries agree.
TURN_GAP_S = 1.00

# First-use costs (CUDA allocations, cuDNN autotuning, encoder first pass)
# are process-global, so one warm-up per shape configuration per process is
# enough; pipelines recreated on settings changes skip it.
_WARMED_CONFIGS: set[tuple] = set()

_LINALG_INIT_LOCK = threading.Lock()
_LINALG_INITIALIZED: set[str] = set()


def _init_torch_linalg(device) -> None:
    """torch initializes its linalg backend lazily on the first call, and
    that initialization is not thread-safe: two threads making the first
    ``torch.inverse`` concurrently raise "lazy wrapper should be called at
    most once". The mesh renderer's camera math calls it from whichever
    thread renders first, and pipeline constructions can overlap across
    Streamlit script runs, so make the first call here under a lock."""
    key = str(device)
    with _LINALG_INIT_LOCK:
        if key not in _LINALG_INITIALIZED:
            torch.inverse(torch.eye(3, device=device))
            _LINALG_INITIALIZED.add(key)


@dataclass
class QueuedAudioFrame:
    frame: av.AudioFrame
    accepted_at: float
    generation: int = 0


@dataclass
class QueuedAudioSamples:
    samples: np.ndarray
    accepted_at: float
    is_filler: bool = False
    generation: int = 0


@dataclass
class ChunkFlushRequest:
    """Complete the streamer's partial chunk with exact silence padding.

    Queued FIFO like audio, so by the time the worker processes it every
    previously pushed sample is already in the streamer buffer and the
    padding is exact. Callers that know a turn is finished (e.g. the
    OpenAI bridge on response.output_audio.done) use this instead of
    waiting for the silence pump's realtime-paced trickle, which arrives
    seconds too late for sub-chunk tails.
    """

    requested_at: float
    generation: int = 0


@dataclass
class PendingAudioChunk:
    samples: np.ndarray
    accepted_at: float

    def split(self, n_samples: int) -> tuple["PendingAudioChunk", "PendingAudioChunk"]:
        head = PendingAudioChunk(
            samples=self.samples[:n_samples],
            accepted_at=self.accepted_at,
        )
        tail = PendingAudioChunk(
            samples=self.samples[n_samples:],
            accepted_at=self.accepted_at + n_samples / SAMPLE_RATE,
        )
        return head, tail


@dataclass
class ConsumedAudioSlice:
    samples: np.ndarray
    first_accepted_at: float | None
    midpoint_accepted_at: float | None
    frame_midpoint_accepted_at: list[float]


@dataclass
class RenderedVideoFrame:
    image: np.ndarray
    motion_produced_at: float
    render_started_at: float
    render_finished_at: float
    audio_midpoint_accepted_at: float | None = None
    published_at: float | None = None
    frame_index: int | None = None
    turn_start_accepted_at: float | None = None


def with_pipeline_metrics(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.metrics_context():
            return method(self, *args, **kwargs)

    return wrapper



class SilentMouthGate:
    """Suppress mouth motion while the incoming audio is silent.

    The corpus behind the streaming models has no still-mouthed frames even
    in real pauses, so models trained on it keep the lips moving through
    silence. This gate freezes only the mouth-dominant motion dimensions
    while silent audio is being decoded and leaves brows and head untouched.
    The held pose ramps in over ``attack_frames``, releases within
    ``release_frames`` of speech resuming, and once fully held settles
    gently toward the neutral closed mouth instead of freezing whatever
    pose speech ended on.

    Blinks do not survive it intact: in tracked blinks about 28% of the
    eyelid closure is carried by ``MOUTH_DIMS``, so while the gate holds
    them most blinks become too shallow to read. ``BlinkInjector`` runs
    after the gate for that reason.
    """

    # Ranked by rendering each dimension's per-std perturbation through
    # FLAME: kept when mean lip-vertex displacement exceeds 0.25 mm and
    # 1.5x the rest of the face. Matches train_code's MOUTH_DIMS.
    MOUTH_DIMS = (0, 1, 2, 3, 5, 6, 9, 10, 11, 103, 104, 105)

    def __init__(self, attack_frames=8, release_frames=2, settle=0.98):
        self._dims = torch.tensor(self.MOUTH_DIMS)
        self._attack = 1.0 / attack_frames
        self._release = 1.0 / release_frames
        self._settle = settle
        self.reset()

    def reset(self):
        self._blend = 0.0
        self._held = None

    @torch.no_grad()
    def process(self, motion, silent):
        """Gate a (T, motion_dim) chunk; ``silent`` covers the whole chunk."""
        if motion.shape[0] == 0 or (not silent and self._blend == 0.0):
            return motion
        dims = self._dims.to(motion.device)
        out = motion.clone()
        for i in range(out.shape[0]):
            frame = out[i, dims]
            if silent:
                self._blend = min(1.0, self._blend + self._attack)
            else:
                self._blend = max(0.0, self._blend - self._release)
            if self._held is None or self._blend == 0.0:
                self._held = frame.clone()
            elif silent and self._blend >= 1.0:
                self._held = self._held * self._settle
            if self._blend > 0.0:
                out[i, dims] = self._held * self._blend + frame * (1.0 - self._blend)
        return out


class BlinkInjector:
    """Overlay stochastic eye blinks on generated motion.

    The streaming models almost never blink, and not at all through
    silence, so this adds blinks at a human rate on top of what the model
    emits. A blink moves the expression along
    ``LIP_CANCELLING_BLINK_DIRECTION``, or ``MEAN_BLINK_DIRECTION`` with
    ``lip_cancel=False``, but only in the expression dimensions outside
    ``SilentMouthGate.MOUTH_DIMS``. Those mouth dimensions (and the pose
    dimensions) are never written and stay bit-identical. Both directions
    close the lids alike. The mean one shifts the lip vertices by about a
    millimetre at the blink peak; the lip-cancelling one needs larger
    coefficients, further from the tracked blinks' per-dimension range.
    Even with the mesh lips nearly still, GAGAvatar still moves the
    rendered mouth slightly during a blink (about 0.4 to 1.3 px at 512 px),
    since it responds to the expression as a whole.

    Interval and duration are drawn per blink. Some models blink on their
    own (the 4 s model with a style does, at a near-human rate during
    speech), so each model blink banks one skipped injection (up to
    ``MAX_CREDITS``), no blink starts while the model's is under way, and an
    injected blink that meets a closing model lid is held back so the two
    together close no further than an injected blink alone closes an open
    eye.
    """

    # Mean expression change from the open eye to the aperture minimum over
    # 2247 tracked blinks in ARTalk's test split. About 28% of that closure
    # lies in MOUTH_DIMS, and the mean tracked blink only half closes the
    # eye, so ``scale`` defaults to 2: the lids then render shut on the mesh
    # and on GAGAvatar.
    MEAN_BLINK_DIRECTION = (
        0.5398, 0.1468, 0.0754, 0.4281, -1.1659, -1.0859, 0.3631, -1.3667, 0.8335, 0.6887,
        -0.7940, 0.8561, 0.1111, -0.3659, 0.3933, -0.7550, -1.0227, -0.2595, -0.5936, 0.7419,
        0.0347, -0.5583, 0.6605, -0.0689, -0.2301, 0.2776, -0.0306, 0.2051, -0.1955, -0.1454,
        0.0303, -0.1508, 0.0710, -0.1161, 0.2551, 0.0254, 0.2801, -0.1077, -0.0311, 0.1190,
        0.0310, -0.0243, 0.0855, 0.0975, -0.1245, 0.2151, -0.0234, -0.2153, -0.0546, 0.0701,
        0.0261, -0.0797, -0.0078, 0.0580, -0.2018, -0.0972, -0.1271, 0.0039, -0.0205, 0.0469,
        0.0302, -0.0449, -0.1207, 0.0041, 0.0641, 0.0827, -0.0768, 0.0233, -0.0048, 0.0303,
        0.0399, -0.0036, 0.0574, 0.0227, -0.0435, -0.0590, -0.0676, -0.0351, 0.1042, 0.0560,
        -0.0341, -0.0020, -0.0800, 0.0229, -0.0695, 0.0734, 0.0347, 0.0331, -0.0048, -0.0075,
        0.0254, 0.0375, 0.0149, 0.0148, -0.0572, 0.0539, 0.0116, -0.0383, -0.0142, 0.0139,
    )
    # FLAME couples the eyelids to the mouth. In tracked blinks the mouth
    # dimensions offset part of that coupling, so the mean blink cut down to
    # the dimensions outside MOUTH_DIMS pulls the lips down by about 1 mm at
    # scale 2. This direction moves every EYELID_PAIRS vector exactly like
    # MEAN_BLINK_DIRECTION, so the lids close to the same aperture at any
    # scale, while the lip landmarks move by only about 0.25 mm. It is a
    # regularized solution: the posterior mean under a prior fitted to the
    # tracked blinks' expression changes, widened by an isotropic term with
    # std 0.2, given those lid vectors and a soft penalty on lip motion.
    # Inside the span of tracked blinks lip and lid motion are tied, so
    # about 40% of its norm lies outside that span. The mouth
    # dimensions are never written and are left at 0.
    LIP_CANCELLING_BLINK_DIRECTION = (
        0.0, 0.0, 0.0, 0.0, -0.4515, 0.0, 0.0, -0.8704, 0.7040, 0.0,
        0.0, 0.0, 0.1094, 0.2725, 0.7314, -0.9717, -1.2486, -0.0639, -1.0610, 1.0376,
        0.0416, -0.4685, 0.8433, 0.0244, -0.6431, 0.5267, -0.3914, 0.8342, -0.4800, -0.4030,
        -0.2565, -0.2049, 0.4608, -0.6416, 0.7937, -0.0519, 0.1582, 0.0179, -0.1105, 0.2654,
        0.0672, -0.1997, 0.1853, 0.4137, -0.2121, 0.2388, 0.2929, -0.4091, -0.3866, 0.3355,
        0.1482, 0.0850, 0.1221, -0.0557, -0.1220, -0.3260, -0.0954, 0.0211, 0.3221, -0.1937,
        0.3464, 0.0864, -0.2661, -0.1751, -0.1520, 0.3361, -0.0023, -0.0789, -0.1598, -0.1416,
        0.0847, -0.0107, 0.0111, -0.2950, -0.2162, -0.0180, -0.0311, 0.0325, 0.2222, -0.0029,
        0.1286, -0.1012, -0.1298, -0.1535, -0.0033, 0.2909, 0.2152, -0.0188, 0.0802, 0.0689,
        -0.0213, 0.0877, 0.1806, -0.0024, -0.1536, -0.2894, -0.0632, -0.2261, -0.1002, 0.2247,
    )
    # Upper/lower eyelid vertices of both eyes: where FLAME's eye landmark
    # reselection (inherited from DECA) puts 68-point landmarks 37/41,
    # 38/40, 43/47 and 44/46.
    EYELID_PAIRS = ((2452, 2360), (2471, 2276), (1292, 827), (1217, 999))
    # Timing measured on the same tracked blinks. The interval is a
    # log-normal fit with right censoring (the gap after a clip's last blink,
    # and clips without any blink, only bound the interval from below); its
    # mean sets the rate. Blink length is the width at half depth, doubled.
    # Its spread is taken from the lower half of the distribution only,
    # because slow lid drift inflates the upper tail.
    RATE_PER_MIN = 16.6
    INTERVAL_LOG_SIGMA = 1.22
    DURATION_MEDIAN_FRAMES = 11.7
    DURATION_LOG_SIGMA = 0.40
    DURATION_RANGE_FRAMES = (5, 23)
    CLOSE_SHARE = 0.38
    # The model's own blinks, judged on the aperture relative to its recent
    # open level (a rolling 90th percentile): a dip below
    # MODEL_DIP_RATIO blocks injection, and one that ends within
    # MAX_MODEL_BLINK_FRAMES after reaching MODEL_BLINK_DEPTH counts as a
    # blink. Longer dips are squints or downward looks.
    OPEN_LEVEL_FRAMES = 2 * FPS
    MODEL_DIP_RATIO = 0.75
    MODEL_BLINK_DEPTH = 0.6
    MAX_MODEL_BLINK_FRAMES = 12
    # Each model blink earns one skipped injection. The cap bounds how long
    # the injector stays quiet once the model stops blinking, e.g. when a
    # turn ends and the model's eyes freeze in silence.
    MAX_CREDITS = 2

    def __init__(self, eyelid_offset, eyelid_basis, scale=2.0, seed=None, lip_cancel=True):
        """``eyelid_offset`` (P, 3) is upper minus lower eyelid vertex of each
        ``EYELID_PAIRS`` entry on the template, ``eyelid_basis`` (P, 3, E) the
        same difference of FLAME's expression blendshapes."""
        direction = self.LIP_CANCELLING_BLINK_DIRECTION if lip_cancel else self.MEAN_BLINK_DIRECTION
        n_exp = len(direction)
        mouth = set(SilentMouthGate.MOUTH_DIMS)
        self._dims = torch.tensor([d for d in range(n_exp) if d not in mouth])
        self._direction = scale * torch.tensor(direction)[self._dims]
        self._offset = torch.as_tensor(eyelid_offset, dtype=torch.float32)
        self._basis = torch.as_tensor(eyelid_basis, dtype=torch.float32)[..., :n_exp]
        # Lid-vector change of a full-weight blink, for the overlap limit.
        self._lid_step = (self._basis[..., self._dims] @ self._direction).numpy()
        frames_per_blink = 60.0 * FPS / self.RATE_PER_MIN
        self._interval_log_mu = math.log(frames_per_blink) - self.INTERVAL_LOG_SIGMA**2 / 2
        # A private generator keeps the timing reproducible under ``seed``
        # and leaves the global RNG streams, which CUDA graph capture
        # registers, untouched.
        self._rng = np.random.default_rng(seed)
        self._device = self._offset.device
        self._recent = deque(maxlen=self.OPEN_LEVEL_FRAMES)
        self._dip_frames = 0
        self._dip_min = 1.0
        self._credits = 0
        self._profile = None
        self._profile_frame = 0
        self._countdown = self._draw_interval()

    def _to_device(self, device):
        if device != self._device:
            self._dims = self._dims.to(device)
            self._direction = self._direction.to(device)
            self._offset = self._offset.to(device)
            self._basis = self._basis.to(device)
            self._device = device

    @classmethod
    def from_flame(cls, flame_model, **kwargs):
        upper = [u for u, _ in cls.EYELID_PAIRS]
        lower = [lo for _, lo in cls.EYELID_PAIRS]
        template = flame_model.v_template.detach().float().cpu()
        # FLAMEModel stacks the shape blendshapes before the expression ones.
        expr = flame_model.shapedirs[:, :, -len(cls.MEAN_BLINK_DIRECTION):].detach().float().cpu()
        return cls(template[upper] - template[lower], expr[upper] - expr[lower], **kwargs)

    def _draw_interval(self):
        frames = self._rng.lognormal(self._interval_log_mu, self.INTERVAL_LOG_SIGMA)
        return max(1, round(frames))

    def _draw_profile(self):
        """Per-frame closure weight: a fast raised-cosine close to 1, then a
        slower reopening that ends at 0."""
        lo, hi = self.DURATION_RANGE_FRAMES
        length = self._rng.lognormal(math.log(self.DURATION_MEDIAN_FRAMES), self.DURATION_LOG_SIGMA)
        length = round(min(max(length, lo), hi))
        closing = max(1, round(length * self.CLOSE_SHARE))
        opening = length - closing
        t_close = np.arange(1, closing + 1) / closing
        t_open = np.arange(1, opening + 1) / opening
        return np.concatenate(
            [0.5 - 0.5 * np.cos(np.pi * t_close), 0.5 + 0.5 * np.cos(np.pi * t_open)]
        )

    @torch.no_grad()
    def _lids(self, motion):
        """Upper-minus-lower eyelid vectors (T, P, 3), linear in the
        expression dims (head and jaw pose are ignored)."""
        self._to_device(motion.device)
        exp = motion[:, : self._basis.shape[-1]].float()
        return self._offset + torch.einsum("pck,tk->tpc", self._basis, exp)

    def aperture(self, motion):
        """Mean eyelid opening per frame."""
        return self._lids(motion).norm(dim=-1).mean(-1)

    def _track_model_blink(self, ratio):
        if ratio < self.MODEL_DIP_RATIO:
            self._dip_frames += 1
            self._dip_min = min(self._dip_min, ratio)
            return
        if 0 < self._dip_frames <= self.MAX_MODEL_BLINK_FRAMES and self._dip_min < self.MODEL_BLINK_DEPTH:
            self._credits = min(self._credits + 1, self.MAX_CREDITS)
        self._dip_frames = 0
        self._dip_min = 1.0

    def _limit_overlap(self, lids, open_level, weight):
        """The largest weight up to ``weight`` that keeps the lids from closing
        further than an injected blink at its peak closes an open eye. Past
        that the lids cross and the opening grows again, so the search is
        over a grid rather than solving for the crossing."""
        open_lids = lids * (open_level / np.linalg.norm(lids, axis=-1).mean())
        shut = np.linalg.norm(open_lids + self._lid_step, axis=-1).mean()
        if np.linalg.norm(lids + weight * self._lid_step, axis=-1).mean() >= shut - 1e-6:
            return weight
        candidates = weight * np.linspace(1.0, 0.0, 21)
        opening = np.linalg.norm(lids[None] + candidates[:, None, None] * self._lid_step, axis=-1).mean(-1)
        ok = np.flatnonzero(opening >= shut - 1e-6)
        return float(candidates[ok[0]]) if ok.size else 0.0

    @torch.no_grad()
    def process(self, motion):
        if motion.shape[0] == 0:
            return motion
        lids = self._lids(motion).cpu().numpy()
        openings = np.linalg.norm(lids, axis=-1).mean(-1)
        weights = np.zeros(motion.shape[0], dtype=np.float32)
        for i, opening in enumerate(openings):
            self._recent.append(opening)
            open_level = np.percentile(self._recent, 90)
            self._track_model_blink(opening / open_level)
            model_blinking = 0 < self._dip_frames <= self.MAX_MODEL_BLINK_FRAMES
            if self._profile is None and self._countdown <= 0 and not model_blinking:
                self._countdown = self._draw_interval()
                if self._credits:
                    self._credits -= 1
                else:
                    self._profile = self._draw_profile()
                    self._profile_frame = 0
            if self._profile is not None:
                weights[i] = self._limit_overlap(lids[i], open_level, self._profile[self._profile_frame])
                self._profile_frame += 1
                if self._profile_frame == len(self._profile):
                    self._profile = None
            self._countdown -= 1
        if not weights.any():
            return motion
        w = torch.from_numpy(weights).to(device=motion.device, dtype=motion.dtype)
        out = motion.clone()
        out[:, self._dims] += w[:, None] * self._direction.to(motion.dtype)
        return out


class ARTalkPipeline:
    """Per-session pipeline holding the streaming model state."""

    def __init__(
        self,
        *,
        model=None,
        streamer=None,
        flame_model,
        mesh_renderer,
        device,
        style_motion=None,
        render_res=DEFAULT_RENDER_RES,
        renderer_mode="mesh",
        gagavatar=None,
        gagavatar_flame=None,
        shape_id=None,
        render_batch_size=DEFAULT_RENDER_BATCH_SIZE,
        output_audio_prebuffer_seconds=DEFAULT_OUTPUT_AUDIO_PREBUFFER_SECONDS,
        output_segment_seconds=DEFAULT_OUTPUT_SEGMENT_SECONDS,
        output_underrun_policy=DEFAULT_OUTPUT_UNDERRUN_POLICY,
        output_rebuffer_seconds=None,
        max_added_latency_seconds=DEFAULT_MAX_ADDED_LATENCY_SECONDS,
        output_playout_reserve_seconds=None,
        renderer_stage_sync=True,
        renderer_output_uint8=False,
        silence_mouth_gate=True,
        blink_injector=False,
        blink_scale=2.0,
        blink_seed=None,
        blink_lip_cancel=True,
        warm_key_extra="",
        profile_trace_dir=None,
        profile_skip_chunks=1,
        profile_max_chunks=2,
    ):
        self._device = device
        # A caller-supplied streamer lets other motion models drive the
        # pipeline; it only has to match ARTalkStreamer's feed/finish/reset
        # surface and emit ARTalk-layout motion frames.
        if streamer is None:
            if model is None:
                raise ValueError("either model or streamer is required")
            streamer = ARTalkStreamer(model, style_motion=style_motion)
        self._streamer = streamer
        self._smoother = CausalSavgolSmoother()
        self._mouth_gate = SilentMouthGate() if silence_mouth_gate else None
        self._blink_injector = (
            BlinkInjector.from_flame(
                flame_model, scale=blink_scale, seed=blink_seed, lip_cancel=blink_lip_cancel
            )
            if blink_injector
            else None
        )
        self._renderer = StreamingRenderer(
            mode=renderer_mode,
            basic_vae=model.basic_vae if model is not None else None,
            flame_model=flame_model,
            mesh_renderer=mesh_renderer,
            gagavatar=gagavatar,
            gagavatar_flame=gagavatar_flame,
            shape_id=shape_id,
            device=device,
            stage_sync=renderer_stage_sync,
            output_uint8=renderer_output_uint8,
        )
        self._renderer_stage_sync = bool(renderer_stage_sync)
        # PyTorch Profiler capture is opt-in and chunk-scoped: profiling every
        # 20 ms audio item would pay CUPTI start/stop costs continuously, so
        # the worker only profiles items expected to cross the model's chunk
        # boundary (the calls that run inference + rendering).
        self._profile_run_dir = None
        self._profile_skip_chunks = max(0, int(profile_skip_chunks))
        self._profile_max_chunks = max(0, int(profile_max_chunks))
        self._profile_chunks_seen = 0
        self._profile_chunks_captured = 0
        self._profiler_results: list[dict] = []
        self._profiler_results_lock = threading.Lock()
        self._profiler_last_error: str | None = None
        if profile_trace_dir:
            run_name = time.strftime("%Y%m%d-%H%M%S") + f"-{uuid.uuid4().hex[:6]}"
            self._profile_run_dir = os.path.join(str(profile_trace_dir), run_name)
            os.makedirs(self._profile_run_dir, exist_ok=True)
            logger.warning(
                "[ARTalkPipeline] profiler traces will be written to %s "
                "(skip=%d, max=%d)",
                self._profile_run_dir,
                self._profile_skip_chunks,
                self._profile_max_chunks,
            )
        self._resampler = av.AudioResampler(
            format="s16", layout="mono", rate=SAMPLE_RATE
        )
        # Video frames are indexed by ARTalk's 25 fps motion clock, not by
        # WebRTC callback count. The audio source callback advances the media
        # clock using the number of real delayed samples it has emitted; the
        # video source callback then serves the newest frame whose index is not
        # ahead of that audio clock. This prevents video from racing ahead when
        # rendering completes before enough delayed audio has actually played.
        self._video_queue: deque[tuple[int, RenderedVideoFrame]] = deque()
        self._video_queue_lock = threading.Lock()
        self._video_queue_max = 200
        # Rendering runs faster than realtime while upstream audio arrives in
        # bursts, so without backpressure the worker renders straight into the
        # queue cap and every publish evicts already-rendered media — audible
        # as skipped fractions of audio. Pause rendering at the high-water
        # mark instead and let playback drain the queue; eviction remains only
        # as a last-resort safety.
        self._video_queue_high_water = 150
        self._next_video_frame_index = 0
        self._last_video_frame_index_served = -1
        self._audio_in_queue: queue.Queue = queue.Queue()
        # Output audio buffer: int16 mono samples at SAMPLE_RATE,
        # produced by the worker as it consumes input audio into the
        # streamer, drained by audio_source_callback at real-time
        # pacing so video and audio share the same ~4 s latency.
        self._audio_out_buffer = np.zeros(0, dtype=np.int16)
        self._audio_out_lock = threading.Lock()
        # Counts only real delayed audio samples emitted to the browser. Silence
        # used for startup, prebuffering, or underrun padding intentionally does
        # not advance this counter, so the video clock freezes instead of
        # drifting through silent gaps.
        self._synced_audio_samples_served = 0
        self._playback_started = False
        # Worker-only staging for input audio that the streamer has
        # accumulated but not yet "consumed" (i.e. produced motion
        # for). When motion fires we move the matching prefix into
        # _audio_out_buffer.
        self._pending_audio_for_output: list[PendingAudioChunk] = []
        # Device-wide utilization (includes other tenants' processes) sampled
        # so stalls can be attributed to GPU contention; None if pynvml is
        # unavailable.
        self._gpu_sampling_ok = torch.device(device).type == "cuda"
        self._last_gpu_sample_s = 0.0
        self._last_real_pushed_at: float | None = None
        # Worker-thread-only turn tracking (see TURN_GAP_S).
        self._last_real_accepted_at: float | None = None
        self._turn_start_accepted_at: float | None = None
        self._stop_event = threading.Event()
        self._worker_busy = False
        # flush_output(discard_in_flight=True) bumps the output generation;
        # the worker stops rendering an item queued under an older one.
        self._output_generation = 0
        self._processing_generation = 0
        self._dbg_calls = 0
        self._last_motion_streamer_elapsed_s = 0.0
        self._render_res = int(render_res)
        self._render_batch_size = max(1, int(render_batch_size))
        self._output_audio_prebuffer_seconds = max(
            0.0,
            float(output_audio_prebuffer_seconds),
        )
        self._output_audio_prebuffer_samples = int(
            SAMPLE_RATE * self._output_audio_prebuffer_seconds
        )
        if output_underrun_policy not in OUTPUT_UNDERRUN_POLICIES:
            raise ValueError(
                "output_underrun_policy must be one of "
                f"{sorted(OUTPUT_UNDERRUN_POLICIES)}, got {output_underrun_policy!r}"
            )
        self._output_underrun_policy = output_underrun_policy
        # Refill target after a mid-content underrun; defaults to the initial
        # prebuffer, the depth already judged enough to start playing.
        self._output_rebuffer_seconds = max(
            0.0,
            float(
                self._output_audio_prebuffer_seconds
                if output_rebuffer_seconds is None
                else output_rebuffer_seconds
            ),
        )
        self._output_rebuffer_samples = int(
            SAMPLE_RATE * self._output_rebuffer_seconds
        )
        # Pausing to refill buys continuity with latency. A jittery producer
        # pays that once; a producer that is durably slower than realtime would
        # otherwise keep paying until playback trails live without bound, so
        # past this ceiling the "rebuffer" policy degrades to "continuous".
        self._max_added_latency_seconds = max(0.0, float(max_added_latency_seconds))
        self._max_added_latency_samples = int(
            SAMPLE_RATE * self._max_added_latency_seconds
        )
        self._added_latency_samples = 0
        # Separates "not started yet" (prebuffer threshold, and silence that is
        # not an underrun) from "paused mid-stream" (rebuffer threshold).
        self._has_played = False
        self._playout_reserve_samples: int | None = None
        # Output arrives a model chunk at a time, so the buffer is a sawtooth
        # with the chunk as its period. Its low point is the reserve, so the
        # window spans one chunk.
        self._reserve_history: deque[tuple[int, int]] = deque(
            maxlen=max(
                1, math.ceil(self._streamer.patch_audio_length / AUDIO_OUT_SAMPLES_PER_FRAME)
            )
        )
        # Net samples steering has added to the buffer depth: repeats count
        # up, drops count down.
        self._reserve_steered_samples = 0
        self._reserve_last_steer_call = 0
        self._audio_callback_count = 0
        self._silent_frames_served = 0
        self._output_segment_seconds = max(1 / FPS, float(output_segment_seconds))
        self._output_segment_min_frames = max(
            1,
            int(round(FPS * self._output_segment_seconds)),
        )
        self._metrics = PipelineMetrics()
        with self.metrics_context() as metrics:
            metrics.set("streamer_chunk_samples", self._streamer.patch_audio_length)
            metrics.set(
                "streamer_chunk_floor_s",
                self._streamer.patch_audio_length / SAMPLE_RATE,
            )
            metrics.set("streamer_frames_per_chunk", self._streamer.frames_per_chunk)
            metrics.set("fps", FPS)
            metrics.set("audio_out_samples_per_frame", AUDIO_OUT_SAMPLES_PER_FRAME)
            metrics.set(
                "audio_samples_per_video_frame",
                AUDIO_SAMPLES_PER_VIDEO_FRAME,
            )
            metrics.set(
                "output_audio_prebuffer_seconds",
                self._output_audio_prebuffer_seconds,
            )
            metrics.set(
                "output_audio_prebuffer_samples",
                self._output_audio_prebuffer_samples,
            )
            # Numeric: the metrics table is rendered as a numeric dataframe,
            # and a string value breaks its Arrow conversion.
            metrics.set(
                "output_underrun_policy_rebuffer",
                1 if self._output_underrun_policy == "rebuffer" else 0,
            )
            metrics.set("output_rebuffer_seconds", self._output_rebuffer_seconds)
            metrics.set("output_rebuffer_samples", self._output_rebuffer_samples)
            metrics.set(
                "max_added_latency_seconds", self._max_added_latency_seconds
            )
            metrics.set("output_segment_seconds", self._output_segment_seconds)
            metrics.set("output_segment_min_frames", self._output_segment_min_frames)
            metrics.set("render_res", self._render_res)
            metrics.set("render_batch_size", self._render_batch_size)
            metrics.set("renderer_stage_sync", 1 if self._renderer_stage_sync else 0)
            metrics.set("profiler_enabled", 1 if self._profile_run_dir else 0)
        self.set_output_playout_reserve(output_playout_reserve_seconds)
        _init_torch_linalg(self._device)
        # The outbound track needs a frame long before any audio has been
        # rendered. Showing the avatar at rest rather than black means it is
        # on screen as soon as the pipeline is ready, instead of appearing
        # only once the first response arrives.
        with self.metrics_context():
            self._initial_placeholder = self._render_resting_frame()
        self._placeholder = self._initial_placeholder
        # warm_key_extra lets callers distinguish renderer variants the
        # pipeline cannot see (precision, compiled/captured modules): each
        # variant pays its own first-use costs, which must happen in warm-up
        # rather than on the first live chunk.
        warm_key = (
            str(device),
            self._renderer.mode,
            self._render_res,
            self._render_batch_size,
            str(warm_key_extra),
        )
        self._warm_key = warm_key
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="ARTalkPipelineWorker",
            daemon=True,
        )
        self._worker_thread.start()

    @contextmanager
    def metrics_context(self):
        with pipeline_metrics_context(self._metrics) as metrics:
            yield metrics

    def metrics_snapshot(self) -> dict:
        return self._metrics.snapshot()

    @property
    def output_underrun_policy(self) -> str:
        return self._output_underrun_policy

    def set_output_underrun_policy(
        self,
        policy: str,
        *,
        rebuffer_seconds: float | None = None,
        max_added_latency_seconds: float | None = None,
    ) -> None:
        """Switch the playback policy on a live pipeline.

        The callbacks read these each time, so changing them takes effect on
        the next audio frame and the two policies can be compared by ear
        within one session instead of across two runs. Rebuilding the pipeline
        would reload the models and drop the conversation.
        """
        if policy not in OUTPUT_UNDERRUN_POLICIES:
            raise ValueError(
                "output_underrun_policy must be one of "
                f"{sorted(OUTPUT_UNDERRUN_POLICIES)}, got {policy!r}"
            )
        with self._audio_out_lock:
            self._output_underrun_policy = policy
            if rebuffer_seconds is not None:
                self._output_rebuffer_seconds = max(0.0, float(rebuffer_seconds))
                self._output_rebuffer_samples = int(
                    SAMPLE_RATE * self._output_rebuffer_seconds
                )
            if max_added_latency_seconds is not None:
                self._max_added_latency_seconds = max(
                    0.0, float(max_added_latency_seconds)
                )
                self._max_added_latency_samples = int(
                    SAMPLE_RATE * self._max_added_latency_seconds
                )
            # Leaving "rebuffer" while paused would otherwise strand playback:
            # under "continuous" nothing re-arms it except a fresh prebuffer.
            if policy == "continuous" and self._has_played:
                self._playback_started = True
        metrics = self._metrics
        metrics.set(
            "output_underrun_policy_rebuffer", 1 if policy == "rebuffer" else 0
        )
        metrics.set("output_rebuffer_seconds", self._output_rebuffer_seconds)
        metrics.set("output_rebuffer_samples", self._output_rebuffer_samples)
        metrics.set("max_added_latency_seconds", self._max_added_latency_seconds)

    def set_output_playout_reserve(self, seconds: float | None) -> None:
        """Steer the output buffer's low point toward ``seconds`` inside
        silences; ``None`` turns steering off.

        The reserve is what absorbs a late delivery without an underrun, and
        every second of it is a second of reply latency. Like the underrun
        policy, it applies from the next audio frame.
        """
        with self._audio_out_lock:
            self._playout_reserve_samples = (
                None if seconds is None else int(SAMPLE_RATE * max(0.0, float(seconds)))
            )
            self._reserve_history.clear()
        # Numeric for the metrics table, as with the policy flag.
        self._metrics.set(
            "output_playout_reserve_seconds", -1.0 if seconds is None else float(seconds)
        )

    def _steer_playout_reserve(self, available: int) -> int:
        """Called under the audio lock while playing. Returns -1 to drop the
        frame at the head of the buffer, +1 to repeat silence instead of
        consuming it, or 0."""
        n = AUDIO_OUT_SAMPLES_PER_FRAME
        target = self._playout_reserve_samples
        history = self._reserve_history
        history.append((available, self._reserve_steered_samples))
        # Timed from arrival, not from when the worker took the input. A
        # backlog in the input queue keeps the worker seconds behind a
        # stream that is still arriving, and it is that stream which keeps
        # the depth.
        last_real = self._last_real_pushed_at
        if (
            target is None
            # Only a stream of real input keeps the depth. Idle filler is
            # topped up to its own lead whenever it runs low, so trimming it
            # would only render frames nobody sees and speed up the idle face.
            or last_real is None
            or time.perf_counter() - last_real
            > self._streamer.patch_audio_length / SAMPLE_RATE
            or len(history) < history.maxlen
            or self._audio_callback_count - self._reserve_last_steer_call
            < PLAYOUT_RESERVE_STEER_EVERY
            or self._silent_frames_served * AUDIO_OUT_PTIME
            < PLAYOUT_RESERVE_SILENCE_BEFORE_S
        ):
            return 0
        ahead = PLAYOUT_RESERVE_SILENCE_AHEAD_FRAMES * n
        # One frame more than the lookahead, so that a drop still leaves a
        # whole frame to play after it.
        if available < ahead + n:
            return 0
        if not _is_silent(self._audio_out_buffer[:ahead]):
            return 0
        # Each past depth, corrected by what steering has added or removed
        # since, is the depth that moment would have now.
        steered = self._reserve_steered_samples
        reserve = min(depth + steered - then for depth, then in history)
        tolerance = int(SAMPLE_RATE * PLAYOUT_RESERVE_TOLERANCE_S)
        if reserve > target + tolerance:
            return -1
        if (
            reserve < target - tolerance
            and self._added_latency_samples < self._max_added_latency_samples
        ):
            return 1
        return 0

    @property
    def last_served_frame(self) -> np.ndarray:
        """The most recent frame handed to the outbound track, as (H, W, 3)
        uint8. Capturing it alongside diagnostics answers whether the pixels
        the server sent match the motion it computed."""
        return self._placeholder

    @with_pipeline_metrics
    def push_audio_frame(self, frame: av.AudioFrame):
        """Fast: enqueue the raw frame, return. The worker handles
        resampling to 16 kHz mono and the heavy inference / render."""
        metrics = current_pipeline_metrics()
        accepted_at = time.perf_counter()
        metrics.set_once("first_audio_push_s", accepted_at)
        metrics.inc("audio_frames_pushed")
        self._record_frame_timestamp("input_audio", frame)
        self._last_real_pushed_at = accepted_at
        self._audio_in_queue.put(
            QueuedAudioFrame(
                frame=frame,
                accepted_at=accepted_at,
                generation=self._output_generation,
            )
        )
        depth = self._audio_in_queue.qsize()
        metrics.set("audio_in_queue_depth", depth)

    @with_pipeline_metrics
    def push_audio_samples(
        self, samples_int16: np.ndarray, *, is_filler: bool = False
    ) -> None:
        """Queue already-resampled 16 kHz mono int16 samples.

        This is useful for app-level glue code that synthesizes filler audio
        between upstream audio chunks. The samples still flow through the
        pipeline worker so ARTalkStreamer, smoothing, and rendering state remain
        single-threaded. ``is_filler`` marks synthesized padding so it does not
        count as real input for turn-latency tracking.
        """
        samples = np.asarray(samples_int16, dtype=np.int16)
        if samples.ndim != 1:
            samples = samples.reshape(-1)
        if samples.size == 0:
            return
        metrics = current_pipeline_metrics()
        accepted_at = time.perf_counter()
        metrics.set_once("first_audio_push_s", accepted_at)
        metrics.inc("audio_sample_chunks_pushed")
        metrics.inc("audio_samples_pushed", samples.size)
        if not is_filler:
            self._last_real_pushed_at = accepted_at
        self._audio_in_queue.put(
            QueuedAudioSamples(
                samples=samples.copy(),
                accepted_at=accepted_at,
                is_filler=is_filler,
                generation=self._output_generation,
            )
        )
        depth = self._audio_in_queue.qsize()
        metrics.set("audio_in_queue_depth", depth)

    def push_silence(self, duration_s: float) -> None:
        n_samples = max(0, int(round(duration_s * SAMPLE_RATE)))
        if n_samples:
            self.push_audio_samples(
                np.zeros(n_samples, dtype=np.int16),
                is_filler=True,
            )

    @with_pipeline_metrics
    def request_chunk_flush(self) -> None:
        """Ask the worker to pad the in-progress partial chunk to the model
        chunk boundary with silence, so its trailing audio renders now."""
        current_pipeline_metrics().inc("chunk_flush_requests")
        self._audio_in_queue.put(
            ChunkFlushRequest(
                requested_at=time.perf_counter(),
                generation=self._output_generation,
            )
        )

    def output_buffer_snapshot(self) -> dict[str, int]:
        with self._audio_out_lock:
            audio_out_buffer_samples = self._audio_out_buffer.size
        return {
            "audio_in_queue_depth": self._audio_in_queue.qsize(),
            "audio_out_buffer_samples": audio_out_buffer_samples,
            "video_queue_depth": self._video_queue_depth(),
            "worker_busy": int(self._worker_busy),
        }

    @with_pipeline_metrics
    def video_source_callback(
        self, pts: int, time_base: fractions.Fraction
    ) -> av.VideoFrame:
        """Synchronous frame producer for streamlit-webrtc's
        ``create_video_source_track``. Drains one frame from
        ``video_queue`` if available, falls back to a black placeholder
        otherwise — the call must return promptly so the outbound
        track keeps firing at its configured fps.
        """
        metrics = current_pipeline_metrics()
        metrics.set_once(
            "first_video_callback_s",
            time.perf_counter(),
        )
        metrics.inc("video_callbacks")
        self._record_callback_timestamp("video_source", pts, time_base)
        target_index = self._media_clock_frame_index()
        rendered_frame, frame_index = self._pop_video_frame_for_media_clock(target_index)
        metrics.set("last_video_target_frame_index", target_index)
        if rendered_frame is None:
            arr = self._placeholder
            metrics.inc("video_placeholder_frames")
            metrics.inc("video_no_ready_frame_callbacks")
        else:
            arr = rendered_frame.image
            self._placeholder = arr
            self._last_video_frame_index_served = frame_index
            metrics.inc("video_frames_served")
            metrics.set("last_video_frame_index_served", frame_index)
            self._record_served_video_lag(target_index, frame_index)
            self._record_served_frame_latency(rendered_frame)
        metrics.set("video_queue_depth", self._video_queue_depth())
        self._record_video_lead(target_index)
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        frame.pts = pts
        frame.time_base = time_base
        return frame

    @with_pipeline_metrics
    def audio_source_callback(
        self, pts: int, time_base: fractions.Fraction
    ) -> av.AudioFrame:
        """Synchronous audio producer paired with the video output so
        both share the model's ~4 s chunk latency. Drains
        ``AUDIO_OUT_SAMPLES_PER_FRAME`` samples from
        ``_audio_out_buffer`` per call, padding with silence when the
        buffer is short (the gap before the first motion fires, or any
        underrun) so the outbound track keeps timestamping at the
        configured ptime.
        """
        metrics = current_pipeline_metrics()
        metrics.set_once(
            "first_audio_callback_s",
            time.perf_counter(),
        )
        metrics.inc("audio_callbacks")
        self._record_callback_timestamp("audio_source", pts, time_base)
        n = AUDIO_OUT_SAMPLES_PER_FRAME
        playback_started_now = False
        rebuffer_started_now = False
        # Sampled before the audio lock: it reads the video queue under that
        # queue's own lock, and the publish path takes the two locks in the
        # opposite order.
        content_in_flight = self._content_in_flight()
        with self._audio_out_lock:
            available = self._audio_out_buffer.size
            budget_spent = (
                self._added_latency_samples >= self._max_added_latency_samples
            )
            if budget_spent:
                # Out of latency budget: resume on the first complete frame and
                # keep doing so, which is exactly the "continuous" policy. This
                # also bounds a pause already in progress, so the budget caps
                # total added latency rather than only the decision to pause.
                start_threshold = n
            elif self._has_played:
                start_threshold = self._output_rebuffer_samples
            else:
                start_threshold = self._output_audio_prebuffer_samples
            if not self._playback_started and available >= start_threshold:
                self._playback_started = True
                self._has_played = True
                playback_started_now = True
            self._audio_callback_count += 1
            steer = 0
            if self._playback_started and available >= n:
                steer = self._steer_playout_reserve(available)
            if steer:
                self._reserve_last_steer_call = self._audio_callback_count
                self._reserve_steered_samples += steer * n
                self._added_latency_samples = max(
                    0, self._added_latency_samples + steer * n
                )
            if steer < 0:
                # The dropped silence still advances the media clock, or the
                # video would fall behind the audio by the same amount.
                self._audio_out_buffer = self._audio_out_buffer[n:]
                self._synced_audio_samples_served += n
                available -= n
            # Do not emit partial audio padded with zeros. That made chunk
            # boundaries audible as clicks/stutters. If the buffer cannot
            # satisfy a complete WebRTC audio frame, emit silence and keep the
            # real-audio media clock stationary until a complete frame is ready.
            if steer > 0:
                samples = np.zeros(n, dtype=np.int16)
                underrun = n
            elif self._playback_started and available >= n:
                samples = self._audio_out_buffer[:n].copy()
                self._audio_out_buffer = self._audio_out_buffer[n:]
                underrun = 0
            else:
                samples = np.zeros(n, dtype=np.int16)
                underrun = n
                if (
                    self._playback_started
                    and self._output_underrun_policy == "rebuffer"
                    and content_in_flight
                    and self._added_latency_samples
                    < self._max_added_latency_samples
                ):
                    self._playback_started = False
                    rebuffer_started_now = True
                    # The refill raises the depth at once, so the depths
                    # before it say nothing about the reserve after it.
                    self._reserve_history.clear()
            if steer > 0 or not underrun:
                if _is_silent(samples):
                    self._silent_frames_served += 1
                else:
                    self._silent_frames_served = 0
            if (
                self._has_played
                and not self._playback_started
                and available >= n
            ):
                # Only silence emitted while a complete frame was available is
                # latency this policy chose to add; starving with an empty
                # buffer would have played silence under either policy.
                self._added_latency_samples += n
            real_samples = n - underrun
            if real_samples:
                self._synced_audio_samples_served += real_samples
            synced_audio_samples = self._synced_audio_samples_served
            buffered = self._audio_out_buffer.size
            playing = self._playback_started
            has_played = self._has_played
            added_latency_samples = self._added_latency_samples
        metrics.inc("audio_frames_served")
        if playback_started_now:
            metrics.inc("audio_playback_starts")
        if rebuffer_started_now:
            metrics.inc("audio_rebuffer_events")
        if steer < 0:
            metrics.inc("audio_reserve_dropped_frames")
        if steer > 0:
            metrics.inc("audio_reserve_repeated_frames")
        elif underrun:
            if not has_played:
                metrics.inc("audio_preplayback_silence_frames")
                metrics.inc("audio_preplayback_silence_samples", underrun)
            elif not playing:
                # Paused to refill. Counted apart from the underrun family so
                # the two policies stay comparable: "continuous" spends its
                # starvation in underrun frames, "rebuffer" in these.
                metrics.inc("audio_rebuffer_frames")
                metrics.inc("audio_rebuffer_samples", underrun)
            elif available > 0:
                metrics.inc("audio_short_buffer_frames")
                metrics.inc("audio_short_buffer_samples", underrun)
            elif content_in_flight:
                # Since the silence pump stopped topping up the buffer during
                # idle, an empty buffer usually means idle, not starvation.
                # Count an underrun only while content is still in flight so
                # the counter keeps meaning "playback starved mid-content".
                metrics.inc("audio_playback_underrun_frames")
                metrics.inc("audio_playback_underrun_samples", underrun)
            else:
                metrics.inc("audio_idle_silence_frames")
                metrics.inc("audio_idle_silence_samples", underrun)
        metrics.set("added_latency_samples", added_latency_samples)
        metrics.set("added_latency_seconds", added_latency_samples / SAMPLE_RATE)
        metrics.set("audio_playback_started", 1 if playing else 0)
        metrics.set("synced_audio_samples_served", synced_audio_samples)
        metrics.set(
            "synced_audio_frame_index",
            synced_audio_samples // AUDIO_SAMPLES_PER_VIDEO_FRAME,
        )
        metrics.set("audio_out_buffer_samples", buffered)
        metrics.set("audio_out_buffer_seconds", buffered / SAMPLE_RATE)
        metrics.observe_min(
            "min_audio_out_buffer_seconds",
            buffered / SAMPLE_RATE,
        )
        metrics.observe_max(
            "max_audio_out_buffer_seconds",
            buffered / SAMPLE_RATE,
        )
        # AudioFrame.from_ndarray for s16 mono expects shape (1, N).
        frame = av.AudioFrame.from_ndarray(
            samples[np.newaxis, :], format="s16", layout="mono"
        )
        frame.sample_rate = SAMPLE_RATE
        frame.pts = pts
        frame.time_base = time_base
        return frame

    def _content_in_flight(self) -> bool:
        """Whether more output audio is still expected, so an empty buffer
        means playback starved rather than the session being idle."""
        last_real = self._last_real_accepted_at
        return (
            self._audio_in_queue.qsize() > 0
            or self._worker_busy
            or self._video_queue_depth() > 0
            or (
                last_real is not None
                and time.perf_counter() - last_real
                < self._streamer.patch_audio_length / SAMPLE_RATE
            )
        )

    def _media_clock_frame_index(self) -> int:
        with self._audio_out_lock:
            samples = self._synced_audio_samples_served
        if samples <= 0:
            return -1
        return int(samples // AUDIO_SAMPLES_PER_VIDEO_FRAME)

    def _pop_video_frame_for_media_clock(
        self,
        target_index: int,
    ) -> tuple[RenderedVideoFrame | None, int | None]:
        # The browser asks for video at a steady cadence even when rendering is
        # bursty. If rendering fell behind and then catches up, multiple queued
        # frames can be older than the audio clock. Drop those stale frames and
        # serve the latest frame at or before the current audio-derived index.
        dropped_for_sync = 0
        turn_start_accepted_at: float | None = None
        with self._video_queue_lock:
            selected: tuple[int, RenderedVideoFrame] | None = None
            while self._video_queue and self._video_queue[0][0] <= target_index:
                selected = self._video_queue.popleft()
                if turn_start_accepted_at is None:
                    turn_start_accepted_at = selected[1].turn_start_accepted_at
                if self._video_queue and self._video_queue[0][0] <= target_index:
                    dropped_for_sync += 1
            depth = len(self._video_queue)
        metrics = current_pipeline_metrics()
        if dropped_for_sync:
            metrics.inc("video_frames_dropped_for_sync", dropped_for_sync)
        metrics.set("video_queue_depth", depth)
        if selected is None:
            return None, None
        frame = selected[1]
        # If the tagged turn-start frame was among the sync-dropped ones,
        # the served frame inherits the tag so the turn is still recorded.
        if frame.turn_start_accepted_at is None and turn_start_accepted_at is not None:
            frame.turn_start_accepted_at = turn_start_accepted_at
        return frame, selected[0]

    def _record_served_frame_latency(self, frame: RenderedVideoFrame) -> None:
        if frame.audio_midpoint_accepted_at is None:
            return
        served_at = time.perf_counter()
        metrics = current_pipeline_metrics()
        served_latency_s = served_at - frame.audio_midpoint_accepted_at
        publish_to_serve_s = (
            served_at - frame.published_at
            if frame.published_at is not None
            else 0.0
        )
        render_to_serve_s = served_at - frame.render_finished_at
        metrics.set("last_frame_audio_to_video_served_latency_s", served_latency_s)
        metrics.set("last_frame_publish_to_serve_latency_s", publish_to_serve_s)
        metrics.set("last_frame_render_to_serve_latency_s", render_to_serve_s)
        metrics.observe_ms("frame_audio_to_video_served_latency", served_latency_s)
        metrics.observe_ms("frame_publish_to_serve_latency", publish_to_serve_s)
        metrics.observe_ms("frame_render_to_serve_latency", render_to_serve_s)
        metrics.observe_min("min_frame_audio_to_video_served_latency_s", served_latency_s)
        metrics.observe_max("max_frame_audio_to_video_served_latency_s", served_latency_s)
        if frame.turn_start_accepted_at is not None:
            turn_latency_s = served_at - frame.turn_start_accepted_at
            metrics.observe_ms("turn_first_frame_latency", turn_latency_s)
            metrics.set("last_turn_first_frame_latency_s", turn_latency_s)
            metrics.inc("turns_served")

    def _record_served_video_lag(
        self,
        target_index: int,
        frame_index: int | None,
    ) -> None:
        if frame_index is None or target_index < 0:
            return
        metrics = current_pipeline_metrics()
        lag_frames = target_index - frame_index
        metrics.set("last_video_served_lag_frames", lag_frames)
        metrics.set("last_video_served_lag_seconds", lag_frames / FPS)
        metrics.observe_max("max_video_served_lag_frames", lag_frames)

    def _record_video_lead(self, target_index: int) -> None:
        with self._video_queue_lock:
            depth = len(self._video_queue)
            first_index = self._video_queue[0][0] if self._video_queue else None
            last_index = self._video_queue[-1][0] if self._video_queue else None
            last_enqueued = self._next_video_frame_index - 1
        metrics = current_pipeline_metrics()
        metrics.set("video_queue_depth", depth)
        if first_index is not None:
            metrics.set("video_queue_first_frame_index", first_index)
        if last_index is not None:
            metrics.set("video_queue_last_frame_index", last_index)
            metrics.set("video_queue_span_frames", last_index - first_index + 1)
            metrics.set(
                "video_queue_span_seconds",
                (last_index - first_index + 1) / FPS,
            )
        if target_index < 0 or last_enqueued < 0:
            return
        lead_frames = last_enqueued - target_index
        metrics.set("video_lead_frames", lead_frames)
        metrics.set("video_lead_seconds", lead_frames / FPS)
        metrics.observe_min("min_video_lead_frames", lead_frames)
        metrics.observe_max("max_video_lead_frames", lead_frames)

    def _record_frame_timestamp(self, prefix: str, frame) -> None:
        if frame.pts is None:
            return
        metrics = current_pipeline_metrics()
        metrics.set(f"last_{prefix}_pts", frame.pts)
        if frame.time_base is not None:
            time_base = float(frame.time_base)
            metrics.set(f"last_{prefix}_time_base", time_base)
            metrics.set(f"last_{prefix}_time_s", frame.pts * time_base)

    def _record_callback_timestamp(
        self,
        prefix: str,
        pts: int | None,
        time_base: fractions.Fraction,
    ) -> None:
        if pts is None:
            return
        metrics = current_pipeline_metrics()
        metrics.set(f"last_{prefix}_pts", pts)
        time_base_s = float(time_base)
        metrics.set(f"last_{prefix}_time_base", time_base_s)
        metrics.set(f"last_{prefix}_time_s", pts * time_base_s)

    @with_pipeline_metrics
    def stop(self):
        # Signal the worker first so any frames it produces past this
        # point are doomed and we can drop the queues underneath.
        self._stop_event.set()
        # Reset the visible placeholder so a stop+restart doesn't
        # show the last frame from the previous session.
        self._placeholder = self._initial_placeholder
        # Output side state.
        with self._audio_out_lock:
            self._audio_out_buffer = np.zeros(0, dtype=np.int16)
            self._synced_audio_samples_served = 0
            self._playback_started = False
            self._has_played = False
            self._added_latency_samples = 0
            self._reserve_history.clear()
        self._pending_audio_for_output = []
        # Drain both transit queues. The worker may still write up to
        # one more chunk between its stop_event check and the queue
        # put, but the caller replaces session_state.pipeline after
        # stop() so any tail frames die with the old pipeline. Model
        # state (_streamer / _smoother internal buffers) is left
        # alone because mutating it from another thread can race
        # with an in-flight inference; it's discarded with the
        # pipeline instance instead.
        self._drain_queue(self._audio_in_queue)
        with self._video_queue_lock:
            self._video_queue.clear()
            self._next_video_frame_index = 0
            self._last_video_frame_index_served = -1
        metrics = current_pipeline_metrics()
        metrics.set("video_queue_depth", 0)
        # Wait for the worker to exit before returning: callers replace the
        # pipeline right after stop(), and the new constructor renders on the
        # calling thread. The worker may be mid-CUDA-graph capture, which
        # registers the process-global RNG generator, so any RNG op on
        # another thread during that window (the photoreal renderer draws
        # noise per frame) raises "Offset increment outside graph capture".
        if (
            self._worker_thread.is_alive()
            and threading.current_thread() is not self._worker_thread
        ):
            self._worker_thread.join(timeout=10.0)
            if self._worker_thread.is_alive():
                logger.warning(
                    "[ARTalkPipeline] worker thread still alive 10 s after stop()"
                )

    @staticmethod
    def _drain_queue(q: queue.Queue):
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                return

    @with_pipeline_metrics
    def flush_output(self, discard_in_flight: bool = False):
        """Drop queued-but-unplayed output and skip the media clock past it.

        For barge-in: when the user interrupts, already-published response
        audio/video should stop playing immediately. The flushed audio is
        credited to the served-samples clock so that frame indices published
        afterwards stay aligned with it — without the credit the clock could
        never reach them and video would freeze permanently. Only
        callback-side state is touched, so this is safe to call from any
        thread; audio already inside the worker (streamer buffer plus the
        chunk currently rendering) still publishes, bounded by one model
        chunk of stale content.

        ``discard_in_flight`` also stops the item the worker is on: it
        publishes nothing more of it and moves on to the next queued item.
        The streamer feed cannot be interrupted, so a flush that lands
        during inference still waits for the whole feed of that item's audio
        (one model step when pushes are kept to at most one model chunk),
        and one that lands while rendering waits for the render batch in
        progress. Audio pushed after the flush then renders next.

        An item carries the generation read when it was pushed. A push from
        another thread that races the flush can read it before the bump and
        reach the queue after the drain, and is then discarded too; audio
        that must survive should be pushed after this call returns.
        """
        metrics = current_pipeline_metrics()
        if discard_in_flight:
            # Bumped before anything is cleared, under the lock the publish
            # check takes, so a segment the worker publishes concurrently is
            # either cleared below or refused.
            with self._video_queue_lock:
                self._output_generation += 1
            metrics.inc("output_flushes_discarding_in_flight")
        self._drain_queue(self._audio_in_queue)
        with self._audio_out_lock:
            flushed_samples = int(self._audio_out_buffer.size)
            self._audio_out_buffer = np.zeros(0, dtype=np.int16)
            self._synced_audio_samples_served += flushed_samples
            synced_audio_samples = self._synced_audio_samples_served
            # Dropping the backlog puts playback back at live, so the latency
            # the rebuffer policy had accumulated is gone with it.
            self._added_latency_samples = 0
            self._reserve_history.clear()
        with self._video_queue_lock:
            flushed_frames = len(self._video_queue)
            self._video_queue.clear()
        metrics.inc("output_flushes")
        metrics.inc("flushed_audio_samples", flushed_samples)
        metrics.inc("flushed_video_frames", flushed_frames)
        metrics.set("audio_out_buffer_samples", 0)
        metrics.set("audio_out_buffer_seconds", 0.0)
        metrics.set("video_queue_depth", 0)
        metrics.set("synced_audio_samples_served", synced_audio_samples)
        metrics.set(
            "synced_audio_frame_index",
            synced_audio_samples // AUDIO_SAMPLES_PER_VIDEO_FRAME,
        )

    def _pop_pending_audio_for_output(self, n_samples: int) -> list[PendingAudioChunk]:
        # ARTalk consumes audio in large model chunks before it can produce
        # motion. Keep the raw input audio staged until the corresponding
        # smoothed motion frames are known, then pop exactly the samples that
        # map to those rendered frames. When a chunk is split, the tail timestamp
        # advances by media duration so latency can be attributed to the
        # relevant video frames rather than the parent chunk's first sample.
        remaining = max(0, n_samples)
        emitted: list[PendingAudioChunk] = []
        while remaining and self._pending_audio_for_output:
            chunk = self._pending_audio_for_output.pop(0)
            if chunk.samples.size <= remaining:
                emitted.append(chunk)
                remaining -= chunk.samples.size
                continue
            head, tail = chunk.split(remaining)
            emitted.append(head)
            self._pending_audio_for_output.insert(0, tail)
            remaining = 0
        pending_samples = sum(chunk.samples.size for chunk in self._pending_audio_for_output)
        metrics = current_pipeline_metrics()
        metrics.set("pending_audio_for_output_samples", pending_samples)
        return emitted

    def _drop_pending_audio_tail(self, n_samples: int) -> None:
        # The newest staged samples are the ones still in the streamer
        # buffer. When the streamer discards them, no frame will ever pair
        # with them, and left staged they would play ahead of the next turn's
        # audio and push it out of sync with its video for the rest of the
        # session.
        remaining = max(0, n_samples)
        while remaining and self._pending_audio_for_output:
            chunk = self._pending_audio_for_output[-1]
            if chunk.samples.size <= remaining:
                self._pending_audio_for_output.pop()
                remaining -= chunk.samples.size
                continue
            head, _ = chunk.split(chunk.samples.size - remaining)
            self._pending_audio_for_output[-1] = head
            remaining = 0
        metrics = current_pipeline_metrics()
        metrics.inc("pending_audio_dropped_at_reset_samples", max(0, n_samples) - remaining)
        metrics.set(
            "pending_audio_for_output_samples",
            sum(chunk.samples.size for chunk in self._pending_audio_for_output),
        )

    @staticmethod
    def _chunk_timestamp_at(chunk: PendingAudioChunk, sample_offset: int) -> float:
        return chunk.accepted_at + sample_offset / SAMPLE_RATE

    @classmethod
    def _timestamp_at_consumed_sample(
        cls,
        consumed_chunks: list[PendingAudioChunk],
        sample_index: int,
    ) -> float | None:
        cursor = 0
        for chunk in consumed_chunks:
            next_cursor = cursor + chunk.samples.size
            if sample_index < next_cursor:
                return cls._chunk_timestamp_at(chunk, sample_index - cursor)
            cursor = next_cursor
        return None

    @classmethod
    def _consume_audio_chunks(
        cls,
        chunks: list[PendingAudioChunk],
        n_samples: int,
    ) -> ConsumedAudioSlice:
        remaining = max(0, n_samples)
        consumed: list[np.ndarray] = []
        consumed_chunks: list[PendingAudioChunk] = []
        accepted_at: float | None = None
        while remaining and chunks:
            chunk = chunks.pop(0)
            if accepted_at is None:
                accepted_at = chunk.accepted_at
            if chunk.samples.size <= remaining:
                consumed.append(chunk.samples)
                consumed_chunks.append(chunk)
                remaining -= chunk.samples.size
                continue
            head, tail = chunk.split(remaining)
            consumed.append(head.samples)
            consumed_chunks.append(head)
            chunks.insert(0, tail)
            remaining = 0
        if not consumed:
            return ConsumedAudioSlice(
                samples=np.zeros(0, dtype=np.int16),
                first_accepted_at=accepted_at,
                midpoint_accepted_at=accepted_at,
                frame_midpoint_accepted_at=[],
            )
        total_samples = sum(chunk.samples.size for chunk in consumed_chunks)
        midpoint_sample = total_samples // 2
        midpoint_accepted_at = cls._timestamp_at_consumed_sample(
            consumed_chunks,
            midpoint_sample,
        )
        frame_midpoint_accepted_at = []
        for start in range(0, total_samples, AUDIO_SAMPLES_PER_VIDEO_FRAME):
            midpoint = min(
                start + AUDIO_SAMPLES_PER_VIDEO_FRAME // 2,
                total_samples - 1,
            )
            timestamp = cls._timestamp_at_consumed_sample(consumed_chunks, midpoint)
            if timestamp is not None:
                frame_midpoint_accepted_at.append(timestamp)
        return ConsumedAudioSlice(
            samples=np.concatenate(consumed),
            first_accepted_at=accepted_at,
            midpoint_accepted_at=midpoint_accepted_at,
            frame_midpoint_accepted_at=frame_midpoint_accepted_at,
        )

    def _publish_output_segment(
        self,
        frames: list[RenderedVideoFrame],
        audio_slice: ConsumedAudioSlice,
        motion_produced_at: float,
        segment_render_started_at: float | None,
        segment_media_offset_s: float = 0.0,
    ) -> None:
        audio = audio_slice.samples
        if not frames and audio.size == 0:
            return
        if self._in_flight_discarded():
            current_pipeline_metrics().inc("discarded_in_flight_frames", len(frames))
            return
        published_at = time.perf_counter()
        # Keep callback locks short. Video is queued before audio, but video
        # display is driven by the real-audio clock, so those frames remain
        # invisible until the matching audio buffer is published and drained by
        # audio_source_callback. Holding both locks together made WebRTC
        # callbacks occasionally wait through segment publication.
        metrics = current_pipeline_metrics()
        dropped_video_frames = 0
        last_frame_index = None
        frame_timestamps = audio_slice.frame_midpoint_accepted_at[: len(frames)]
        for frame, accepted_at in zip(frames, frame_timestamps):
            frame.audio_midpoint_accepted_at = accepted_at
            frame.published_at = published_at
        if self._turn_start_accepted_at is not None:
            # Tag the first frame whose audio reaches the pending turn start;
            # earlier frames in the segment cover pre-turn filler audio.
            for frame, accepted_at in zip(frames, frame_timestamps):
                if accepted_at >= self._turn_start_accepted_at:
                    frame.turn_start_accepted_at = self._turn_start_accepted_at
                    self._turn_start_accepted_at = None
                    break
        publish_video_t0 = time.perf_counter()
        with self._video_queue_lock:
            if self._in_flight_discarded():
                metrics.inc("discarded_in_flight_frames", len(frames))
                return
            for frame in frames:
                frame_index = self._next_video_frame_index
                self._next_video_frame_index += 1
                frame.frame_index = frame_index
                while len(self._video_queue) >= self._video_queue_max:
                    self._video_queue.popleft()
                    dropped_video_frames += 1
                self._video_queue.append((frame_index, frame))
                last_frame_index = frame_index
            video_depth = len(self._video_queue)
            front_frame_index = self._video_queue[0][0] if self._video_queue else None
        metrics.observe_ms(
            "post_model_publish_video_queue",
            time.perf_counter() - publish_video_t0,
        )
        if dropped_video_frames and front_frame_index is not None:
            # The video queue is bounded but the audio buffer is not; without
            # this, audio paired with the evicted frames still plays and the
            # video freezes until the clock reaches the surviving frames.
            # Fast-forward playback to the surviving front frame instead.
            with self._audio_out_lock:
                skip = (
                    front_frame_index * AUDIO_SAMPLES_PER_VIDEO_FRAME
                    - self._synced_audio_samples_served
                )
                skip = min(max(skip, 0), int(self._audio_out_buffer.size))
                if skip:
                    self._audio_out_buffer = self._audio_out_buffer[skip:]
                    self._synced_audio_samples_served += skip
                synced_audio_samples = self._synced_audio_samples_served
            if skip:
                metrics.inc("audio_samples_skipped_for_dropped_video", skip)
                metrics.set("synced_audio_samples_served", synced_audio_samples)
                metrics.set(
                    "synced_audio_frame_index",
                    synced_audio_samples // AUDIO_SAMPLES_PER_VIDEO_FRAME,
                )
        publish_audio_t0 = time.perf_counter()
        with self._audio_out_lock:
            if self._in_flight_discarded():
                # The flush that bumped the generation clears the frames
                # queued above. Credit their audio to the clock as the flush
                # would have, or the next frame indices stay out of its reach.
                self._synced_audio_samples_served += int(audio.size)
                audio = audio[:0]
            if audio.size:
                self._audio_out_buffer = np.concatenate(
                    [self._audio_out_buffer, audio]
                )
            audio_buffered = self._audio_out_buffer.size
        metrics.observe_ms(
            "post_model_publish_audio_buffer",
            time.perf_counter() - publish_audio_t0,
        )
        publish_metrics_t0 = time.perf_counter()
        if dropped_video_frames:
            metrics.inc("video_frames_dropped", dropped_video_frames)
        if last_frame_index is not None:
            metrics.set("last_video_frame_index_enqueued", last_frame_index)
        metrics.set("video_queue_depth", video_depth)
        metrics.set("audio_out_buffer_samples", audio_buffered)
        metrics.set("audio_out_buffer_seconds", audio_buffered / SAMPLE_RATE)
        metrics.observe_min(
            "min_audio_out_buffer_seconds",
            audio_buffered / SAMPLE_RATE,
        )
        metrics.observe_max(
            "max_audio_out_buffer_seconds",
            audio_buffered / SAMPLE_RATE,
        )
        metrics.inc("output_segments_published")
        metrics.inc("output_segment_frames", len(frames))
        metrics.inc("output_segment_audio_samples", audio.size)
        metrics.set("last_output_segment_frames", len(frames))
        metrics.set("last_output_segment_audio_samples", audio.size)
        if frames and audio_slice.first_accepted_at is not None:
            pre_model_compute_s = self._last_motion_streamer_elapsed_s
            frames_with_audio = [
                frame for frame in frames if frame.audio_midpoint_accepted_at is not None
            ]
            frame_latencies_s = [
                published_at - frame.audio_midpoint_accepted_at
                for frame in frames_with_audio
            ]
            frame_pre_model_s = [
                frame.motion_produced_at - frame.audio_midpoint_accepted_at
                for frame in frames_with_audio
            ]
            frame_render_s = [
                frame.render_finished_at - frame.render_started_at
                for frame in frames_with_audio
            ]
            frame_render_to_publish_s = [
                published_at - frame.render_finished_at for frame in frames_with_audio
            ]
            frame_pre_model_wait_s = [
                max(0.0, latency_s - pre_model_compute_s)
                for latency_s in frame_pre_model_s
            ]
            for latency_s in frame_latencies_s:
                metrics.observe_ms("frame_audio_to_video_latency", latency_s)
                metrics.observe_min("min_frame_audio_to_video_latency_s", latency_s)
                metrics.observe_max("max_frame_audio_to_video_latency_s", latency_s)
            for latency_s in frame_pre_model_s:
                metrics.observe_ms("frame_pre_model_latency", latency_s)
            for latency_s in frame_render_s:
                metrics.observe_ms("frame_render_latency", latency_s)
            for latency_s in frame_render_to_publish_s:
                metrics.observe_ms("frame_render_to_publish_latency", latency_s)
            if frame_latencies_s:
                mid_index = len(frame_latencies_s) // 2
                frame_first_latency_s = frame_latencies_s[0]
                frame_midpoint_latency_s = frame_latencies_s[mid_index]
                frame_last_latency_s = frame_latencies_s[-1]
                frame_pre_model_first_s = frame_pre_model_s[0]
                frame_pre_model_midpoint_s = frame_pre_model_s[mid_index]
                frame_pre_model_last_s = frame_pre_model_s[-1]
                frame_pre_model_wait_first_s = frame_pre_model_wait_s[0]
                frame_pre_model_wait_midpoint_s = frame_pre_model_wait_s[mid_index]
                frame_pre_model_wait_last_s = frame_pre_model_wait_s[-1]
                frame_render_midpoint_s = frame_render_s[mid_index]
                frame_render_to_publish_midpoint_s = frame_render_to_publish_s[mid_index]
                metrics.set(
                    "last_frame_audio_to_video_first_latency_s",
                    frame_first_latency_s,
                )
                metrics.set(
                    "last_frame_audio_to_video_midpoint_latency_s",
                    frame_midpoint_latency_s,
                )
                metrics.set(
                    "last_frame_audio_to_video_last_latency_s",
                    frame_last_latency_s,
                )
                metrics.set("last_frame_pre_model_first_latency_s", frame_pre_model_first_s)
                metrics.set(
                    "last_frame_pre_model_midpoint_latency_s",
                    frame_pre_model_midpoint_s,
                )
                metrics.set("last_frame_pre_model_last_latency_s", frame_pre_model_last_s)
                metrics.set(
                    "last_frame_pre_model_wait_first_s",
                    frame_pre_model_wait_first_s,
                )
                metrics.set(
                    "last_frame_pre_model_wait_midpoint_s",
                    frame_pre_model_wait_midpoint_s,
                )
                metrics.set(
                    "last_frame_pre_model_wait_last_s",
                    frame_pre_model_wait_last_s,
                )
                metrics.set("last_frame_render_midpoint_latency_s", frame_render_midpoint_s)
                metrics.set(
                    "last_frame_render_to_publish_midpoint_latency_s",
                    frame_render_to_publish_midpoint_s,
                )
                metrics.observe_ms(
                    "frame_audio_to_video_first_latency",
                    frame_first_latency_s,
                )
                metrics.observe_ms(
                    "frame_audio_to_video_midpoint_latency",
                    frame_midpoint_latency_s,
                )
                metrics.observe_ms(
                    "frame_audio_to_video_last_latency",
                    frame_last_latency_s,
                )
                metrics.observe_ms(
                    "frame_pre_model_first_latency",
                    frame_pre_model_first_s,
                )
                metrics.observe_ms(
                    "frame_pre_model_midpoint_latency",
                    frame_pre_model_midpoint_s,
                )
                metrics.observe_ms(
                    "frame_pre_model_last_latency",
                    frame_pre_model_last_s,
                )
                metrics.observe_ms(
                    "frame_pre_model_wait_first",
                    frame_pre_model_wait_first_s,
                )
                metrics.observe_ms(
                    "frame_pre_model_wait_midpoint",
                    frame_pre_model_wait_midpoint_s,
                )
                metrics.observe_ms(
                    "frame_pre_model_wait_last",
                    frame_pre_model_wait_last_s,
                )
                metrics.observe_ms(
                    "frame_render_midpoint_latency",
                    frame_render_midpoint_s,
                )
                metrics.observe_ms(
                    "frame_render_to_publish_midpoint_latency",
                    frame_render_to_publish_midpoint_s,
                )
            audio_to_video_latency_s = published_at - audio_slice.first_accepted_at
            midpoint_latency_s = (
                published_at - audio_slice.midpoint_accepted_at
                if audio_slice.midpoint_accepted_at is not None
                else audio_to_video_latency_s
            )
            latency_anchor_at = (
                audio_slice.midpoint_accepted_at
                if audio_slice.midpoint_accepted_at is not None
                else audio_slice.first_accepted_at
            )
            pre_model_s = motion_produced_at - latency_anchor_at
            post_model_s = published_at - motion_produced_at
            render_s = (
                published_at - segment_render_started_at
                if segment_render_started_at is not None
                else 0.0
            )
            pre_render_wait_s = post_model_s - render_s
            post_model_excess_s = max(0.0, post_model_s - segment_media_offset_s)
            pre_model_wait_s = max(0.0, pre_model_s - pre_model_compute_s)
            post_model_publish_overhead_s = max(
                0.0,
                post_model_s - pre_render_wait_s - render_s,
            )
            metrics.set(
                "last_audio_to_video_latency_s",
                audio_to_video_latency_s,
            )
            metrics.set(
                "last_midpoint_audio_to_video_latency_s",
                midpoint_latency_s,
            )
            metrics.set("last_pre_model_latency_s", pre_model_s)
            metrics.set("last_post_model_latency_s", post_model_s)
            metrics.set("last_post_model_excess_latency_s", post_model_excess_s)
            metrics.set("last_pre_render_wait_latency_s", pre_render_wait_s)
            metrics.set("last_segment_render_latency_s", render_s)
            metrics.set("last_pre_model_chunk_wait_s", pre_model_wait_s)
            metrics.set("last_pre_model_streamer_compute_s", pre_model_compute_s)
            metrics.set("last_post_model_render_window_s", render_s)
            metrics.set(
                "last_post_model_publish_overhead_s",
                post_model_publish_overhead_s,
            )
            metrics.observe_ms(
                "audio_to_video_latency",
                audio_to_video_latency_s,
            )
            metrics.observe_ms(
                "audio_midpoint_to_video_latency",
                midpoint_latency_s,
            )
            metrics.observe_ms("pre_model_latency", pre_model_s)
            metrics.observe_ms("post_model_latency", post_model_s)
            metrics.observe_ms("post_model_excess_latency", post_model_excess_s)
            metrics.observe_ms("pre_render_wait_latency", pre_render_wait_s)
            metrics.observe_ms("segment_render_latency", render_s)
            metrics.observe_ms("pre_model_chunk_wait", pre_model_wait_s)
            metrics.observe_ms("pre_model_streamer_compute", pre_model_compute_s)
            metrics.observe_ms("post_model_render_window", render_s)
            metrics.observe_ms(
                "post_model_publish_overhead",
                post_model_publish_overhead_s,
            )
            metrics.observe_min(
                "min_audio_to_video_latency_s",
                audio_to_video_latency_s,
            )
            metrics.observe_max(
                "max_audio_to_video_latency_s",
                audio_to_video_latency_s,
            )
        metrics.observe_ms(
            "post_model_publish_metrics_update",
            time.perf_counter() - publish_metrics_t0,
        )
        self._record_video_lead(self._media_clock_frame_index())

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def _warm_up_pipeline(self):
        """Run one silent model chunk through the full streamer → smoother →
        renderer path and discard the output.

        Pays first-use costs (CUDA allocations, cuDNN autotuning, audio
        encoder first pass) at startup instead of during the session's first
        turn. Output queues are never touched, and the streamer/smoother are
        reset afterwards so real inference starts from the same state as an
        un-warmed pipeline.
        """
        with observe_pipeline_duration("pipeline_warmup"):
            with pipeline_metrics_scope("warmup"):
                silence = torch.zeros(
                    self._streamer.patch_audio_length,
                    dtype=torch.float32,
                )
                with observe_pipeline_duration("streamer_feed"):
                    motion = self._streamer.feed(silence)
                with observe_pipeline_duration("smoother_feed"):
                    smoothed = self._smoother.feed(motion)
                with observe_pipeline_duration("render_chunks"):
                    for start in range(0, smoothed.shape[0], self._render_batch_size):
                        batch = smoothed[start : start + self._render_batch_size]
                        rgb_batch, _ = self._renderer.render_batch_profile(batch)
                        self._rgb_batch_to_arrays(rgb_batch)
                    # Steady-state chunks emit frames_per_chunk frames, whose
                    # tail renders as a smaller remainder batch. That batch
                    # shape must be warmed too (cuDNN autotune, and
                    # torch.compile recompiles per shape — a cold remainder
                    # would stall the first real chunk mid-session).
                    remainder = (
                        self._streamer.frames_per_chunk % self._render_batch_size
                    )
                    if remainder and smoothed.shape[0] >= remainder:
                        rgb_batch, _ = self._renderer.render_batch_profile(
                            smoothed[:remainder]
                        )
                        self._rgb_batch_to_arrays(rgb_batch)
        self._streamer.reset()
        self._smoother.reset()
        if self._mouth_gate is not None:
            self._mouth_gate.reset()

    @torch.no_grad()
    def _render_resting_frame(self) -> np.ndarray:
        motion = torch.zeros(
            1, self._streamer.motion_dim, device=self._device, dtype=torch.float32
        )
        rgb_batch, _ = self._renderer.render_batch_profile(motion)
        return self._rgb_batch_to_arrays(rgb_batch)[0]

    def _rgb_batch_to_arrays(self, rgb_batch):
        """Batch tensor from the renderer -> (T, H, W, 3) uint8 ndarray.

        With renderer_output_uint8 the renderer already converted on the GPU
        and this is a plain view; otherwise convert the float batch here.
        """
        if rgb_batch.dtype == torch.uint8:
            return rgb_batch.numpy()
        return (
            (rgb_batch * 255.0)
            .clamp_(0, 255)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
            .numpy()
        )

    def _gpu_utilization_percent(self) -> int | None:
        if not self._gpu_sampling_ok:
            return None
        try:
            return int(torch.cuda.utilization(self._device))
        except Exception:
            self._gpu_sampling_ok = False
            return None

    def _sample_gpu_status(self):
        now = time.perf_counter()
        if now - self._last_gpu_sample_s < 1.0:
            return
        self._last_gpu_sample_s = now
        util = self._gpu_utilization_percent()
        if util is None:
            return
        metrics = current_pipeline_metrics()
        metrics.set("gpu_utilization_percent", util)
        metrics.observe_max("max_gpu_utilization_percent", util)
        try:
            metrics.set("gpu_sm_clock_mhz", int(torch.cuda.clock_rate(self._device)))
        except Exception:
            pass

    def _worker_loop(self):
        with self.metrics_context():
            # Warm up on this thread, before any audio is consumed:
            # first-use costs stay off the live path, and compiled or
            # graph-captured modules record their CUDA graphs on the
            # thread that will replay them (torch.compile's cudagraphs
            # fall back to a slow path when replayed cross-thread).
            if self._warm_key not in _WARMED_CONFIGS:
                try:
                    self._warm_up_pipeline()
                except Exception:
                    # A failed warm-up only forfeits the precomputation;
                    # a genuinely broken pipeline surfaces identically on
                    # the first live chunk, with per-item error handling.
                    logger.exception("pipeline warm-up failed")
                _WARMED_CONFIGS.add(self._warm_key)
            while not self._stop_event.is_set():
                self._sample_gpu_status()
                try:
                    item = self._audio_in_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                metrics = current_pipeline_metrics()
                metrics.set(
                    "audio_in_queue_depth",
                    self._audio_in_queue.qsize(),
                )
                self._processing_generation = getattr(
                    item, "generation", self._output_generation
                )
                self._worker_busy = True
                metrics.set("worker_busy", 1)
                try:
                    if self._should_profile_item(item):
                        self._process_worker_item_profiled(item)
                    else:
                        self._process_worker_item(item)
                except Exception:
                    logger.exception("[ARTalkPipeline] worker error")
                finally:
                    self._worker_busy = False
                    metrics.set("worker_busy", 0)

    def _process_worker_item(self, item):
        if isinstance(item, ChunkFlushRequest):
            buffered = int(self._streamer._audio_buffer.shape[0])
            if buffered == 0:
                return
            chunk_samples = self._streamer.patch_audio_length
            pad = chunk_samples - buffered
            metrics = current_pipeline_metrics()
            metrics.inc("chunk_flush_padded_samples", pad)
            # The model needs a whole chunk, but only the frames covering
            # real audio are worth publishing: the rest decode to an idle
            # face, and rendering them costs as much as a full chunk of
            # speech while leaving the avatar idling after every response.
            turn_end_frames = math.ceil(buffered / AUDIO_SAMPLES_PER_VIDEO_FRAME)
            metrics.inc(
                "chunk_flush_skipped_frames",
                self._streamer.frames_per_chunk - turn_end_frames,
            )
            self._process_sample_chunk(
                np.zeros(pad, dtype=np.int16),
                time.perf_counter(),
                is_filler=True,
                turn_end_frames=turn_end_frames,
            )
            # Drop the pad that no published frame pairs with; left staged it
            # would shift the next chunk's audio against its video.
            unpaired = chunk_samples - turn_end_frames * AUDIO_SAMPLES_PER_VIDEO_FRAME
            if unpaired > 0:
                self._pop_pending_audio_for_output(unpaired)
        elif isinstance(item, QueuedAudioSamples):
            self._process_sample_chunk(
                item.samples,
                item.accepted_at,
                is_filler=item.is_filler,
            )
        elif isinstance(item, QueuedAudioFrame):
            self._process_input_frame(
                item.frame,
                item.accepted_at,
            )
        elif isinstance(item, np.ndarray):
            self._process_sample_chunk(
                item,
                time.perf_counter(),
            )
        else:
            self._process_input_frame(
                item,
                time.perf_counter(),
            )

    def _estimate_item_samples_16k(self, item) -> int:
        """Estimate how many 16 kHz samples ``item`` contributes post-resample."""
        if isinstance(item, QueuedAudioSamples):
            return int(item.samples.size)
        if isinstance(item, np.ndarray):
            return int(item.size)
        frame = item.frame if isinstance(item, QueuedAudioFrame) else item
        n_samples = getattr(frame, "samples", 0) or 0
        rate = getattr(frame, "sample_rate", 0) or SAMPLE_RATE
        return int(n_samples * SAMPLE_RATE / rate)

    def _should_profile_item(self, item) -> bool:
        if self._profile_run_dir is None:
            return False
        if self._profile_chunks_captured >= self._profile_max_chunks:
            return False
        buffered = self._streamer._audio_buffer.shape[0]
        incoming = self._estimate_item_samples_16k(item)
        if buffered + incoming < self._streamer.patch_audio_length:
            return False
        self._profile_chunks_seen += 1
        return self._profile_chunks_seen > self._profile_skip_chunks

    def _process_worker_item_profiled(self, item):
        metrics = current_pipeline_metrics()
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.device(self._device).type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        # Profiler failures must never take the audio item down with them:
        # process the item unprofiled when the profiler cannot start, and
        # record the error so the UI can surface it instead of appearing to
        # wait forever.
        try:
            prof = torch.profiler.profile(activities=activities)
            prof.__enter__()
        except Exception as exc:
            logger.exception("[ARTalkPipeline] profiler start failed")
            self._set_profiler_error(f"{type(exc).__name__}: {exc}")
            self._process_worker_item(item)
            return
        stop_failed = False
        try:
            self._process_worker_item(item)
        finally:
            try:
                prof.__exit__(None, None, None)
            except Exception as exc:
                logger.exception("[ARTalkPipeline] profiler stop failed")
                self._set_profiler_error(f"{type(exc).__name__}: {exc}")
                stop_failed = True
        if stop_failed:
            return
        self._profile_chunks_captured += 1
        # Export + summary can take seconds for a 4-second chunk trace; doing
        # that on the worker thread stalls audio/video output right after the
        # capture, so hand the finished profile off to a background thread.
        threading.Thread(
            target=self._export_profiler_capture,
            args=(prof, self._profile_chunks_seen, self._profile_chunks_captured),
            name="ARTalkProfilerExport",
            daemon=True,
        ).start()

    def _export_profiler_capture(self, prof, chunk_index, capture_index):
        with self.metrics_context():
            metrics = current_pipeline_metrics()
            trace_path = os.path.join(
                self._profile_run_dir,
                f"chunk-{chunk_index:03d}.json",
            )
            export_t0 = time.perf_counter()
            try:
                prof.export_chrome_trace(trace_path)
            except Exception as exc:
                logger.exception("[ARTalkPipeline] profiler trace export failed")
                self._set_profiler_error(f"{type(exc).__name__}: {exc}")
                return
            metrics.observe_ms(
                "profiler_trace_export", time.perf_counter() - export_t0
            )
            metrics.inc("profiler_traces_captured")
            summary_t0 = time.perf_counter()
            sort_by = (
                "self_cuda_time_total"
                if torch.device(self._device).type == "cuda"
                else "self_cpu_time_total"
            )
            try:
                summary_table = prof.key_averages().table(
                    sort_by=sort_by, row_limit=30
                )
            except Exception:
                logger.exception("[ARTalkPipeline] profiler summary build failed")
                summary_table = ""
            metrics.observe_ms(
                "profiler_summary_build", time.perf_counter() - summary_t0
            )
            if summary_table:
                # Persist next to the trace so UIs can show summaries from
                # earlier pipeline instances (the in-memory results below die
                # with this pipeline on session restarts).
                summary_path = os.path.splitext(trace_path)[0] + "-summary.txt"
                try:
                    with open(summary_path, "w") as f:
                        f.write(summary_table)
                except OSError:
                    logger.exception(
                        "[ARTalkPipeline] profiler summary write failed"
                    )
            with self._profiler_results_lock:
                self._profiler_results.append(
                    {
                        "chunk_index": chunk_index,
                        "trace_path": trace_path,
                        "summary_table": summary_table,
                        "captured_at_s": time.time(),
                    }
                )
            logger.warning(
                "[ARTalkPipeline] profiler trace exported (%d/%d): %s",
                capture_index,
                self._profile_max_chunks,
                trace_path,
            )

    def _set_profiler_error(self, message: str) -> None:
        with self._profiler_results_lock:
            self._profiler_last_error = message

    @property
    def profiler_run_dir(self) -> str | None:
        return self._profile_run_dir

    @property
    def profiler_max_chunks(self) -> int:
        return self._profile_max_chunks

    def profiler_status(self) -> dict:
        """Snapshot of profiler configuration and capture progress."""
        with self._profiler_results_lock:
            last_error = self._profiler_last_error
        return {
            "run_dir": self._profile_run_dir,
            "skip_chunks": self._profile_skip_chunks,
            "max_chunks": self._profile_max_chunks,
            "chunks_seen": self._profile_chunks_seen,
            "chunks_captured": self._profile_chunks_captured,
            "last_error": last_error,
        }

    def profiler_results(self) -> list[dict]:
        """Snapshot of captured profiler summaries (oldest first)."""
        with self._profiler_results_lock:
            return list(self._profiler_results)

    def _process_input_frame(
        self,
        frame: av.AudioFrame,
        accepted_at: float,
    ):
        # Resample to 16 kHz mono int16 once; the same chunks are both
        # staged for outbound audio (delayed-emit, paired with rendered
        # video below) and fed to the streamer for motion inference.
        metrics = current_pipeline_metrics()
        with observe_pipeline_duration("resample"):
            with torch.profiler.record_function("artalk.resample"):
                resampled = self._resampler.resample(frame)
        if not isinstance(resampled, list):
            resampled = [resampled]
        for rf in resampled:
            arr = rf.to_ndarray()
            if arr.ndim == 2:
                arr = arr[0]
            if arr.size == 0:
                continue
            samples = arr.astype(np.int16, copy=True)
            metrics.inc("audio_chunks_resampled")
            metrics.inc("audio_samples_resampled", samples.size)
            self._process_sample_chunk(samples, accepted_at)

    def _process_sample_chunk(
        self,
        samples_int16: np.ndarray,
        accepted_at: float,
        is_filler: bool = False,
        turn_end_frames: int | None = None,
    ) -> None:
        if not is_filler:
            if (
                self._last_real_accepted_at is None
                or accepted_at - self._last_real_accepted_at > TURN_GAP_S
            ):
                self._turn_start_accepted_at = accepted_at
                current_pipeline_metrics().inc("turns_started")
                # Idle filler between turns saturates the streamer's motion
                # context with the model's near-static silence face, an
                # attractor that speech frequently fails to escape. Zeroed
                # context is in-distribution (context dropout during
                # training), so start every turn from it. This runs on the
                # worker thread, which owns the streamer state.
                self._drop_pending_audio_tail(int(self._streamer._audio_buffer.shape[0]))
                self._streamer.reset()
                current_pipeline_metrics().inc("streamer_context_resets")
            self._last_real_accepted_at = accepted_at
        self._pending_audio_for_output.append(
            PendingAudioChunk(
                samples=samples_int16,
                accepted_at=accepted_at,
            )
        )
        self._process_audio_chunk(samples_int16, turn_end_frames=turn_end_frames)

    def _process_audio_chunk(
        self,
        samples_int16: np.ndarray,
        turn_end_frames: int | None = None,
    ):
        """``turn_end_frames`` marks a chunk that completes a turn: publish
        only that many frames and drain the smoother, so the chunk's trailing
        padding never reaches the renderer."""
        metrics = current_pipeline_metrics()
        metrics.set_once("first_audio_process_s", time.perf_counter())
        samples_t = torch.from_numpy(
            samples_int16.astype(np.float32) / 32768.0
        ).to(self._device)
        buffered_t = self._streamer._audio_buffer
        buf_before = buffered_t.shape[0]
        streamer_t0 = time.perf_counter()
        with torch.profiler.record_function("artalk.streamer_feed"):
            motion = self._streamer.feed(samples_t)
        if self._mouth_gate is not None and motion.shape[0]:
            # Silence is judged on the audio each emitted chunk was decoded
            # from, not on the item that completed it: that item can be a
            # quiet instant inside speech, which would freeze the whole chunk.
            chunk_frames = self._streamer.frames_per_chunk
            fed_t = torch.cat([buffered_t.to(samples_t.dtype), samples_t])
            chunk_audio = fed_t[: motion.shape[0] * AUDIO_SAMPLES_PER_VIDEO_FRAME].split(
                chunk_frames * AUDIO_SAMPLES_PER_VIDEO_FRAME
            )
            # A flush-padded chunk reads as silence but its published frames
            # are the buffered speech tail, so it never engages the gate.
            motion = torch.cat([
                self._mouth_gate.process(
                    chunk,
                    turn_end_frames is None and float(audio.square().mean().sqrt()) < 0.005,
                )
                for chunk, audio in zip(motion.split(chunk_frames), chunk_audio)
            ])
        streamer_elapsed_s = time.perf_counter() - streamer_t0
        if turn_end_frames is not None:
            motion = motion[:turn_end_frames]
        metrics.observe_ms("artalk_streamer_feed", streamer_elapsed_s)
        buf_after = self._streamer._audio_buffer.shape[0]
        metrics.inc("streamer_feed_calls")
        metrics.inc("audio_samples_fed_to_streamer", samples_int16.size)
        metrics.set("streamer_buffer_samples", buf_after)
        self._dbg_calls += 1
        pending_out_total = sum(p.samples.size for p in self._pending_audio_for_output)
        metrics.set("pending_audio_for_output_samples", pending_out_total)
        if self._dbg_calls <= 3 or self._dbg_calls % 50 == 0:
            logger.warning(
                "[ARTalkPipeline] call#%d in_samples=%d buf_before=%d "
                "buf_after=%d motion=%s audio_q=%d video_q=%d "
                "audio_out_buf=%d pending_out=%d",
                self._dbg_calls,
                samples_int16.size,
                buf_before,
                buf_after,
                tuple(motion.shape),
                self._audio_in_queue.qsize(),
                self._video_queue_depth(),
                self._audio_out_buffer.size,
                pending_out_total,
            )
        if motion.shape[0] == 0:
            return
        self._last_motion_streamer_elapsed_s = streamer_elapsed_s
        motion_produced_at = time.perf_counter()
        if metrics.set_once("first_motion_s", motion_produced_at):
            snapshot = metrics.snapshot()["counters"]
            first_audio = snapshot.get("first_audio_push_s") or snapshot.get(
                "first_audio_process_s"
            )
            if first_audio is not None:
                metrics.set(
                    "first_motion_latency_s",
                    motion_produced_at - first_audio,
                )
        metrics.inc("motion_chunks_produced")
        metrics.inc("motion_frames_produced", motion.shape[0])
        metrics.set("last_motion_frames", motion.shape[0])
        metrics.set("last_motion_s", motion_produced_at)

        logger.warning(
            "[ARTalkPipeline] motion produced call#%d motion=%s",
            self._dbg_calls,
            tuple(motion.shape),
        )

        smoother_t0 = time.perf_counter()
        with torch.profiler.record_function("artalk.smoother_feed"):
            smoothed = self._smoother.feed(motion)
            if turn_end_frames is not None:
                smoothed = torch.cat([smoothed, self._smoother.finish()], dim=0)
        smoother_elapsed_s = time.perf_counter() - smoother_t0
        metrics.observe_ms("smoother_feed", smoother_elapsed_s)
        metrics.observe_ms("post_model_smoother_feed", smoother_elapsed_s)
        metrics.inc("smoothed_frames_produced", smoothed.shape[0])
        metrics.set("last_smoothed_frames", smoothed.shape[0])
        if smoothed.shape[0] == 0:
            return
        if self._blink_injector is not None:
            # After the gate and the smoother, so neither damps the blink.
            smoothed = self._blink_injector.process(smoothed)
        # Couple output audio with frames that will actually be rendered. The
        # smoother can emit fewer frames than the raw model chunk, so using
        # smoothed.shape rather than motion.shape avoids releasing audio for
        # video frames that do not exist. Each frame maps to 640 samples at
        # 16 kHz / 25 fps.
        n_audio_samples_out = smoothed.shape[0] * SAMPLE_RATE // FPS
        audio_emit_t0 = time.perf_counter()
        emitted_audio_chunks = self._pop_pending_audio_for_output(n_audio_samples_out)
        emitted_audio_samples = sum(chunk.samples.size for chunk in emitted_audio_chunks)
        metrics.observe_ms(
            "post_model_audio_emit_prepare",
            time.perf_counter() - audio_emit_t0,
        )
        metrics.inc("audio_samples_emitted", emitted_audio_samples)
        metrics.set("last_audio_samples_emitted", emitted_audio_samples)
        render_chunk_t0 = time.perf_counter()
        rendered_in_chunk = 0
        segment_frames: list[RenderedVideoFrame] = []
        segment_render_started_at: float | None = None
        first_segment_render_started_at: float | None = None
        segment_index = 0
        segment_start_frame_in_chunk = 0

        def publish_pending_segment() -> None:
            nonlocal segment_frames, segment_render_started_at, segment_index
            if not segment_frames:
                return
            # Rendering a full ARTalk chunk can be slightly slower than the
            # chunk's 4.0 seconds of audio. Publishing only after the full chunk
            # caused audible gaps between chunks. Publishing around 1 second at
            # a time gives the output buffer chances to refill while the rest of
            # the chunk is still rendering, but keeps segments large enough to
            # avoid the previous per-render-batch crackle.
            segment_media_offset_s = 0.0
            segment_render_offset_s = 0.0
            segment_excess_s = 0.0
            if segment_render_started_at is not None:
                segment_render_offset_s = segment_render_started_at - motion_produced_at
                segment_media_offset_s = segment_start_frame_in_chunk / FPS
                segment_excess_s = max(
                    0.0,
                    segment_render_offset_s - segment_media_offset_s,
                )
            with pipeline_metrics_tags(
                pipeline_call=self._dbg_calls,
                segment_index=segment_index,
                segment_start_frame=segment_start_frame_in_chunk,
                segment_frames=len(segment_frames),
                segment_media_offset_s=segment_media_offset_s,
                segment_render_offset_s=segment_render_offset_s,
                segment_excess_s=segment_excess_s,
                audio_in_queue_depth=self._audio_in_queue.qsize(),
                video_queue_depth=self._video_queue_depth(),
                audio_out_buffer_s=self._audio_out_buffer.size / SAMPLE_RATE,
            ) as segment_metrics:
                n_audio_samples = len(segment_frames) * AUDIO_SAMPLES_PER_VIDEO_FRAME
                pair_t0 = time.perf_counter()
                audio_slice = self._consume_audio_chunks(
                    emitted_audio_chunks,
                    n_audio_samples,
                )
                segment_metrics.observe_ms(
                    "post_model_segment_audio_pairing",
                    time.perf_counter() - pair_t0,
                )
                segment_metrics.observe_ms(
                    "pre_render_wait_segment_start_offset",
                    segment_render_offset_s,
                )
                segment_metrics.observe_ms(
                    "pre_render_wait_segment_media_offset",
                    segment_media_offset_s,
                )
                segment_metrics.observe_ms(
                    "pre_render_wait_segment_excess_over_media",
                    segment_excess_s,
                )
                if first_segment_render_started_at is not None:
                    segment_metrics.observe_ms(
                        "pre_render_wait_prior_segment_backlog",
                        segment_render_started_at - first_segment_render_started_at,
                    )
                segment_metrics.set("last_pre_render_wait_segment_index", segment_index)
                segment_metrics.set(
                    "last_pre_render_wait_segment_start_frame",
                    segment_start_frame_in_chunk,
                )
                segment_metrics.set(
                    "last_pre_render_wait_segment_frames",
                    len(segment_frames),
                )
                segment_metrics.set(
                    "last_pre_render_wait_segment_render_offset_s",
                    segment_render_offset_s,
                )
                segment_metrics.set(
                    "last_pre_render_wait_segment_media_offset_s",
                    segment_media_offset_s,
                )
                segment_metrics.set(
                    "last_pre_render_wait_segment_excess_s",
                    segment_excess_s,
                )
                publish_t0 = time.perf_counter()
                with torch.profiler.record_function("artalk.publish_segment"):
                    self._publish_output_segment(
                        segment_frames,
                        audio_slice,
                        motion_produced_at,
                        segment_render_started_at,
                        segment_media_offset_s,
                    )
                segment_metrics.observe_ms(
                    "post_model_publish_segment",
                    time.perf_counter() - publish_t0,
                )
            segment_index += 1
            segment_frames = []
            segment_render_started_at = None

        for start in range(0, smoothed.shape[0], self._render_batch_size):
            backpressure_t0 = None
            while (
                self._video_queue_depth() >= self._video_queue_high_water
                and not self._stop_event.is_set()
            ):
                if backpressure_t0 is None:
                    backpressure_t0 = time.perf_counter()
                    metrics.inc("render_backpressure_waits")
                time.sleep(0.05)
            if backpressure_t0 is not None:
                metrics.observe_ms(
                    "render_backpressure_wait",
                    time.perf_counter() - backpressure_t0,
                )
            if self._stop_event.is_set():
                return
            if self._in_flight_discarded():
                metrics.inc(
                    "discarded_in_flight_frames",
                    len(segment_frames) + smoothed.shape[0] - start,
                )
                return
            motion_batch = smoothed[start : start + self._render_batch_size]
            render_t0 = time.perf_counter()
            if segment_render_started_at is None:
                segment_render_started_at = render_t0
                segment_start_frame_in_chunk = rendered_in_chunk
                if first_segment_render_started_at is None:
                    first_segment_render_started_at = render_t0
                    metrics.observe_ms(
                        "pre_render_wait_first_render_start",
                        first_segment_render_started_at - motion_produced_at,
                    )
            with pipeline_metrics_tags(
                pipeline_call=self._dbg_calls,
                segment_index=segment_index,
                segment_start_frame=segment_start_frame_in_chunk,
                render_batch_index=start // self._render_batch_size,
                render_start_frame=rendered_in_chunk,
                render_batch_frames=motion_batch.shape[0],
                audio_in_queue_depth=self._audio_in_queue.qsize(),
                video_queue_depth=self._video_queue_depth(),
                audio_out_buffer_s=self._audio_out_buffer.size / SAMPLE_RATE,
                gpu_util_pct=self._gpu_utilization_percent(),
            ) as render_metrics:
                with torch.profiler.record_function("artalk.render_batch"):
                    rgb_batch, render_timings = self._renderer.render_batch_profile(
                        motion_batch
                    )
                for key, elapsed_s in render_timings.items():
                    render_metrics.observe_ms(key, elapsed_s)
                render_metrics.observe_ms(
                    "avatar_render_batch",
                    time.perf_counter() - render_t0,
                )
                render_metrics.inc("render_batches")
                render_metrics.inc("render_batch_frames", motion_batch.shape[0])
                convert_t0 = time.perf_counter()
                with torch.profiler.record_function("artalk.rgb_batch_to_numpy"):
                    arr_batch = self._rgb_batch_to_arrays(rgb_batch)
                render_metrics.observe_ms(
                    "rgb_batch_to_numpy",
                    time.perf_counter() - convert_t0,
                )
                render_finished_at = time.perf_counter()
            for arr in arr_batch:
                segment_frames.append(
                    RenderedVideoFrame(
                        image=arr,
                        motion_produced_at=motion_produced_at,
                        render_started_at=render_t0,
                        render_finished_at=render_finished_at,
                    )
                )
                metrics.inc("rendered_frames")
                rendered_in_chunk += 1
                metrics.set("last_rendered_s", time.perf_counter())
            if len(segment_frames) >= self._output_segment_min_frames:
                publish_pending_segment()
        publish_pending_segment()
        render_chunk_elapsed = time.perf_counter() - render_chunk_t0
        metrics.observe_ms("render_chunk_total", render_chunk_elapsed)
        metrics.set("last_render_chunk_frames", rendered_in_chunk)
        metrics.set("last_render_chunk_s", render_chunk_elapsed)
        render_chunk_media_s = rendered_in_chunk / FPS if rendered_in_chunk else 0.0
        metrics.set("last_render_chunk_media_s", render_chunk_media_s)
        if render_chunk_media_s > 0:
            metrics.set(
                "last_render_realtime_ratio",
                render_chunk_elapsed / render_chunk_media_s,
            )
        if render_chunk_elapsed > 0:
            metrics.set(
                "last_render_chunk_fps",
                rendered_in_chunk / render_chunk_elapsed,
            )
        logger.warning(
            "[ARTalkPipeline] frames rendered call#%d video_q=%d "
            "audio_out_buf=%d",
            self._dbg_calls,
            self._video_queue_depth(),
            self._audio_out_buffer.size,
        )

    def _in_flight_discarded(self) -> bool:
        return self._processing_generation != self._output_generation

    def _video_queue_depth(self) -> int:
        with self._video_queue_lock:
            return len(self._video_queue)
