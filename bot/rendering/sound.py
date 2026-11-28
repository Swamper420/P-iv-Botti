"""Zero-dependency procedural audio synthesizer for 4:3 Windows XP CRT desktop videos.

Generates a synchronized 44.1 kHz stereo WAV soundtrack using pure NumPy DSP:
- Hero-level time-varying 4-formant anime desktop waifu vocalizations
  ("UwU~", "OwO?!", "Nyaa~!", "Hai~!", "Kyaa~!", "Ehehe~!", sad "Uuu...")
  mixed front-and-center as the loudest, main sounds with subtle sidechain ducking
- Supporting 2000s Windows XP-inspired electric-piano chimes (open, error chord,
  Explorer navigation click, taskbar balloon pop, completion chime)
- Subtle vintage CRT monitor hum, PC tower fan bed, CRT power-on degauss thump,
  beige ball-mouse microswitch clicks, cloth mouse-pad swishes, scrollbar drag
  ratchets, and 7200 RPM IDE hard-drive seek chatter
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from typing import Any, Sequence
import wave

import numpy as np

SAMPLE_RATE = 44100


@dataclass(frozen=True)
class SoundEvent:
    """Single timestamped sound effect cue extracted from a video storyboard."""

    time_s: float
    kind: str
    pan: float = 0.0
    gain: float = 1.0
    duration_s: float = 0.0
    pitch: float = 1.0


# ---------------------------------------------------------------------------
# Fast frequency-domain DSP helpers (pure NumPy, sub-millisecond)
# ---------------------------------------------------------------------------


def _fft_lowpass(x: np.ndarray, sr: int, cutoff_hz: float, order: float = 2.0) -> np.ndarray:
    n = len(x)
    if n < 4 or cutoff_hz <= 0:
        return x.copy()
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(x)
    gain = 1.0 / np.sqrt(1.0 + (freqs / max(1.0, cutoff_hz)) ** (2.0 * order))
    return np.fft.irfft(spec * gain, n=n)


def _fft_bandpass(
    x: np.ndarray, sr: int, low_hz: float, high_hz: float, order: float = 2.0
) -> np.ndarray:
    n = len(x)
    if n < 4:
        return x.copy()
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(x)
    safe_f = np.maximum(freqs, 1e-6)
    hp = 1.0 / np.sqrt(1.0 + (max(1.0, low_hz) / safe_f) ** (2.0 * order))
    hp[0] = 0.0
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(low_hz + 1.0, high_hz)) ** (2.0 * order))
    return np.fft.irfft(spec * hp * lp, n=n)


def _pink_noise(n: int, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Generate unit-peak smooth 1/f pink noise via FFT shaping."""
    if n < 4:
        return np.zeros(n, dtype=np.float64)
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(white)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n)
    peak = float(np.max(np.abs(pink)))
    return pink / peak if peak > 1e-9 else pink


def _env_ad(n: int, attack_s: float, decay_tau_s: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Smooth linear-attack / exponential-decay amplitude envelope."""
    t = np.arange(n, dtype=np.float64) / sr
    atk = np.minimum(1.0, t / max(1e-4, attack_s))
    dec = np.exp(-np.maximum(0.0, t - attack_s) / max(1e-4, decay_tau_s))
    env = atk * dec
    tail = min(n // 4, int(0.012 * sr))
    if tail > 1:
        env[-tail:] *= np.linspace(1.0, 0.0, tail)
    return env


def _mix_into(
    bus: np.ndarray,
    t_sec: float,
    signal: np.ndarray,
    *,
    gain: float = 1.0,
    pan: float = 0.0,
    sr: int = SAMPLE_RATE,
) -> None:
    """Mix a mono (N,) or stereo (N, 2) signal onto the stereo bus with constant-power pan."""
    if signal.size == 0 or gain == 0.0:
        return
    start = int(round(t_sec * sr))
    if start >= bus.shape[0]:
        return
    sig_start = 0
    if start < 0:
        sig_start = -start
        start = 0
    avail = bus.shape[0] - start
    sig_len = signal.shape[0] - sig_start
    n = min(avail, sig_len)
    if n <= 0:
        return

    chunk = signal[sig_start : sig_start + n]
    if chunk.ndim == 2:
        bus[start : start + n] += chunk * gain
    else:
        p = max(-1.0, min(1.0, float(pan)))
        angle = (p + 1.0) * (math.pi * 0.25)
        l_gain = math.cos(angle) * gain
        r_gain = math.sin(angle) * gain
        bus[start : start + n, 0] += chunk * l_gain
        bus[start : start + n, 1] += chunk * r_gain


def _apply_stereo_room(bus: np.ndarray, sr: int = SAMPLE_RATE, wet: float = 0.16) -> np.ndarray:
    """Add warm early-reflection room ambience to a stereo bus without external deps."""
    if bus.shape[0] < 64 or wet <= 0.0:
        return bus
    taps = (
        (19.0, 0.34, 0.26, True),
        (31.0, 0.24, 0.32, False),
        (47.0, 0.20, 0.16, True),
        (71.0, 0.14, 0.18, False),
        (103.0, 0.10, 0.08, True),
        (149.0, 0.06, 0.07, False),
    )
    rev = np.zeros_like(bus)
    n = bus.shape[0]
    for d_ms, lg, rg, cross in taps:
        d = int(round(d_ms * sr / 1000.0))
        if d <= 0 or d >= n:
            continue
        if cross:
            rev[d:, 0] += bus[:-d, 1] * lg
            rev[d:, 1] += bus[:-d, 0] * rg
        else:
            rev[d:, 0] += bus[:-d, 0] * lg
            rev[d:, 1] += bus[:-d, 1] * rg
    rev[:, 0] = _fft_lowpass(rev[:, 0], sr, 3600.0, order=1.5)
    rev[:, 1] = _fft_lowpass(rev[:, 1], sr, 3600.0, order=1.5)
    return bus + rev * wet


# ---------------------------------------------------------------------------
# Hero Anime Waifu Time-Varying 4-Formant Vocal Synthesizer ("UwU~", "Nyaa~", ...)
# ---------------------------------------------------------------------------


def _interp_curve(knots: Sequence[tuple[float, float]], n: int) -> np.ndarray:
    xs = np.array([k[0] for k in knots], dtype=np.float64)
    ys = np.array([k[1] for k in knots], dtype=np.float64)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    return np.interp(u, xs, ys)


def _rosenberg_glottal(phase: np.ndarray) -> np.ndarray:
    """Warm, breathy, velvety female anime glottal excitation pulse."""
    p = np.mod(phase / (2.0 * math.pi), 1.0)
    t_open = 0.62
    t_close = 0.86
    g = np.zeros_like(p)
    m1 = p < t_open
    m2 = (p >= t_open) & (p < t_close)
    g[m1] = 0.5 * (1.0 - np.cos(math.pi * p[m1] / t_open))
    g[m2] = np.cos(0.5 * math.pi * (p[m2] - t_open) / (t_close - t_open))
    dg = np.diff(g, prepend=g[0])
    # Richer fundamental & softer glottal closure for an intimate, silky timbre
    return dg * 4.0 + 0.68 * np.sin(phase)


def _synth_vocal_utterance(
    dur_s: float,
    f0_knots: Sequence[tuple[float, float]],
    f1_knots: Sequence[tuple[float, float]],
    f2_knots: Sequence[tuple[float, float]],
    f3_knots: Sequence[tuple[float, float]],
    amp_knots: Sequence[tuple[float, float]],
    *,
    breath_knots: Sequence[tuple[float, float]] | None = None,
    nasal_knots: Sequence[tuple[float, float]] | None = None,
    burst_ms: float | None = None,
    burst_hz: float = 2500.0,
    vibrato_hz: float = 5.8,
    vibrato_cents: float = 15.0,
    seed: int = 1,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Vectorized Hann-OLA time-varying 4-formant vocal tract synthesizer."""
    n = max(1024, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)

    f0 = _interp_curve(f0_knots, n)
    vib_depth = (2.0 ** (vibrato_cents / 1200.0) - 1.0) * np.minimum(1.0, t / 0.11)
    f0_vib = f0 * (1.0 + vib_depth * np.sin(2.0 * math.pi * vibrato_hz * t))
    phase = 2.0 * math.pi * np.cumsum(f0_vib) / sr

    voiced = _rosenberg_glottal(phase)
    noise = rng.standard_normal(n)
    breath = _interp_curve(breath_knots, n) if breath_knots else np.full(n, 0.10)
    amp = _interp_curve(amp_knots, n)
    voice_weight = np.clip(1.0 - breath * 0.88, 0.0, 1.0)
    exc = voiced * voice_weight + noise * breath * 0.72

    if burst_ms is not None:
        bn = int(0.020 * sr)
        b0 = int(burst_ms * sr / 1000.0)
        if 0 <= b0 and b0 + bn < n:
            tb = np.arange(bn, dtype=np.float64) / sr
            b_noise = rng.standard_normal(bn) * np.exp(-tb / 0.0038)
            freqs_b = np.fft.rfftfreq(bn, 1.0 / sr)
            spec_b = np.fft.rfft(b_noise)
            bp = 1.0 / np.sqrt(1.0 + ((freqs_b - burst_hz) / 600.0) ** 2)
            exc[b0 : b0 + bn] += np.fft.irfft(spec_b * bp, n=bn) * 3.0

    # Vectorized Overlap-Add STFT time-varying cascade 4-formant filter
    win_len = 512
    hop = 128
    pad = win_len
    exc_pad = np.pad(exc, (pad, pad))
    n_frames = 1 + (len(exc_pad) - win_len) // hop
    idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = exc_pad[idx]

    win = np.hanning(win_len)
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    freqs = np.fft.rfftfreq(win_len, 1.0 / sr)[None, :]

    centers = np.clip((np.arange(n_frames) * hop + win_len * 0.5 - pad) / max(1, n), 0.0, 1.0)
    f1 = np.interp(centers, [k[0] for k in f1_knots], [k[1] for k in f1_knots])[:, None]
    f2 = np.interp(centers, [k[0] for k in f2_knots], [k[1] for k in f2_knots])[:, None]
    f3 = np.interp(centers, [k[0] for k in f3_knots], [k[1] for k in f3_knots])[:, None]
    f4 = np.full_like(f3, 4300.0)
    nasal = (
        np.interp(centers, [k[0] for k in nasal_knots], [k[1] for k in nasal_knots])[:, None]
        if nasal_knots
        else np.zeros_like(f1)
    )

    def _res(f: np.ndarray, f0_c: np.ndarray | float, bw: float) -> np.ndarray:
        return (f0_c ** 2) / np.sqrt((f0_c ** 2 - f ** 2) ** 2 + (bw * f) ** 2 + 1e-6)

    H = (
        _res(freqs, f1, 98.0)
        * _res(freqs, f2, 155.0)
        * _res(freqs, f3, 245.0)
        * _res(freqs, f4, 380.0)
    )
    if nasal_knots:
        H_nasal = _res(freqs, 290.0, 82.0) * (0.35 + 0.65 * _res(freqs, 2250.0, 280.0))
        H = (1.0 - nasal) * H + nasal * H_nasal * 3.0

    # Smooth, warm vocal spectral tilt so intimate breathy vocals sound silky & sensual
    tilt = 1.0 / np.sqrt(1.0 + (freqs / 1720.0) ** 2)
    lp = 1.0 / np.sqrt(1.0 + (freqs / 4600.0) ** 6)
    hp = 1.0 / np.sqrt(1.0 + (155.0 / np.maximum(freqs, 1.0)) ** 4)
    hp[:, 0] = 0.0
    H = H * tilt * lp * hp
    H = H / (np.sqrt(np.mean(H ** 2, axis=1, keepdims=True)) + 1e-6)

    out_frames = np.fft.irfft(spec * H, n=win_len, axis=1) * win[None, :]
    out_pad = np.zeros(len(exc_pad), dtype=np.float64)
    win_sum = np.zeros(len(exc_pad), dtype=np.float64)
    for i_f in range(n_frames):
        s0 = i_f * hop
        out_pad[s0 : s0 + win_len] += out_frames[i_f]
        win_sum[s0 : s0 + win_len] += win ** 2

    out = out_pad[pad : pad + n] / np.maximum(win_sum[pad : pad + n], 1e-6)
    out = out * amp
    fi = min(n // 8, int(0.012 * sr))
    fo = min(n // 4, int(0.032 * sr))
    out[:fi] *= np.linspace(0.0, 1.0, fi)
    out[-fo:] *= np.linspace(1.0, 0.0, fo)
    peak = float(np.max(np.abs(out)))
    return out / peak if peak > 1e-9 else out


def _synth_waifu_voice(kind: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize warm, breathy, sensual anime desktop waifu vocals."""
    if kind == "waifu_uwu":
        # Silky, breathy, intimate "UwU~" with warm low-mid purr and trailing sigh
        return _synth_vocal_utterance(
            0.54,
            f0_knots=[(0.0, 295), (0.26, 275), (0.44, 245), (0.64, 330), (0.86, 355), (1.0, 315)],
            f1_knots=[(0.0, 355), (0.28, 335), (0.44, 225), (0.58, 365), (1.0, 345)],
            f2_knots=[(0.0, 960), (0.28, 880), (0.44, 570), (0.58, 1010), (1.0, 920)],
            f3_knots=[(0.0, 2650), (0.44, 2400), (1.0, 2720)],
            amp_knots=[
                (0.0, 0.06),
                (0.10, 0.92),
                (0.32, 0.84),
                (0.45, 0.34),
                (0.62, 1.0),
                (0.86, 0.88),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.34), (0.14, 0.19), (0.45, 0.14), (0.84, 0.24), (1.0, 0.42)],
            vibrato_hz=5.0,
            vibrato_cents=20.0,
            seed=101,
            sr=sr,
        )

    if kind == "waifu_owo":
        # Alluring, teasing rising "OwO~?"
        return _synth_vocal_utterance(
            0.50,
            f0_knots=[(0.0, 275), (0.25, 260), (0.43, 240), (0.65, 325), (0.88, 375), (1.0, 385)],
            f1_knots=[(0.0, 520), (0.26, 500), (0.43, 235), (0.60, 540), (1.0, 515)],
            f2_knots=[(0.0, 1020), (0.26, 970), (0.43, 580), (0.60, 1040), (1.0, 990)],
            f3_knots=[(0.0, 2720), (0.43, 2460), (1.0, 2780)],
            amp_knots=[
                (0.0, 0.06),
                (0.10, 0.90),
                (0.30, 0.82),
                (0.44, 0.32),
                (0.62, 1.0),
                (0.88, 0.88),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.30), (0.14, 0.18), (0.86, 0.24), (1.0, 0.38)],
            vibrato_hz=5.2,
            vibrato_cents=18.0,
            seed=102,
            sr=sr,
        )

    if kind == "waifu_nyaa":
        # Sultry, purring, drawn-out "Nyaa~" (warm nasal /n/ -> smooth /j/ -> breathy /a:/)
        return _synth_vocal_utterance(
            0.56,
            f0_knots=[(0.0, 275), (0.18, 305), (0.38, 355), (0.64, 345), (0.86, 295), (1.0, 268)],
            f1_knots=[(0.0, 285), (0.18, 315), (0.36, 860), (0.85, 880), (1.0, 820)],
            f2_knots=[(0.0, 1980), (0.20, 2650), (0.38, 1520), (0.85, 1480), (1.0, 1420)],
            f3_knots=[(0.0, 2780), (0.20, 3280), (0.40, 2980), (1.0, 2920)],
            amp_knots=[
                (0.0, 0.0),
                (0.08, 0.58),
                (0.20, 0.78),
                (0.35, 1.0),
                (0.82, 0.86),
                (1.0, 0.0),
            ],
            nasal_knots=[(0.0, 0.95), (0.18, 0.82), (0.28, 0.0), (1.0, 0.0)],
            breath_knots=[(0.0, 0.14), (0.28, 0.20), (0.82, 0.28), (1.0, 0.42)],
            vibrato_hz=5.0,
            vibrato_cents=22.0,
            seed=103,
            sr=sr,
        )

    if kind == "waifu_hai":
        # Soft, intimate breathy "Hai~"
        return _synth_vocal_utterance(
            0.42,
            f0_knots=[(0.0, 290), (0.22, 305), (0.56, 345), (0.86, 365), (1.0, 335)],
            f1_knots=[(0.0, 840), (0.42, 850), (0.68, 350), (1.0, 335)],
            f2_knots=[(0.0, 1540), (0.42, 1580), (0.68, 2580), (1.0, 2640)],
            f3_knots=[(0.0, 2980), (0.68, 3280), (1.0, 3320)],
            amp_knots=[
                (0.0, 0.0),
                (0.08, 0.62),
                (0.22, 0.96),
                (0.56, 1.0),
                (0.86, 0.82),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.96), (0.18, 0.78), (0.26, 0.20), (0.85, 0.24), (1.0, 0.38)],
            vibrato_hz=4.8,
            vibrato_cents=16.0,
            seed=104,
            sr=sr,
        )

    if kind == "waifu_kyaa":
        # Warm, delighted "Kyaa~" (softened attack, velvety vowel)
        return _synth_vocal_utterance(
            0.50,
            f0_knots=[(0.0, 320), (0.16, 345), (0.36, 405), (0.66, 375), (0.86, 330), (1.0, 305)],
            f1_knots=[(0.0, 310), (0.15, 335), (0.33, 890), (1.0, 850)],
            f2_knots=[(0.0, 2450), (0.15, 2680), (0.35, 1540), (1.0, 1490)],
            f3_knots=[(0.0, 3180), (0.35, 2980), (1.0, 2920)],
            amp_knots=[
                (0.0, 0.0),
                (0.05, 0.56),
                (0.15, 0.88),
                (0.30, 1.0),
                (0.82, 0.86),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.90), (0.12, 0.68), (0.20, 0.18), (0.84, 0.26), (1.0, 0.38)],
            burst_ms=9.0,
            burst_hz=2350.0,
            vibrato_hz=5.2,
            vibrato_cents=20.0,
            seed=105,
            sr=sr,
        )

    if kind == "waifu_ehehe":
        # Soft, breathy, teasing giggle "Fufufu~ / Ehehe~"
        return _synth_vocal_utterance(
            0.56,
            f0_knots=[
                (0.0, 295),
                (0.20, 328),
                (0.34, 295),
                (0.54, 345),
                (0.68, 308),
                (0.86, 360),
                (1.0, 320),
            ],
            f1_knots=[(0.0, 520), (1.0, 545)],
            f2_knots=[(0.0, 2120), (1.0, 2180)],
            f3_knots=[(0.0, 2980), (1.0, 3020)],
            amp_knots=[
                (0.0, 0.0),
                (0.07, 0.90),
                (0.22, 0.80),
                (0.31, 0.24),
                (0.41, 0.95),
                (0.56, 0.84),
                (0.65, 0.24),
                (0.75, 1.0),
                (0.90, 0.80),
                (1.0, 0.0),
            ],
            breath_knots=[
                (0.0, 0.24),
                (0.24, 0.20),
                (0.31, 0.86),
                (0.39, 0.20),
                (0.58, 0.20),
                (0.65, 0.86),
                (0.74, 0.20),
                (1.0, 0.36),
            ],
            vibrato_hz=4.9,
            vibrato_cents=16.0,
            seed=106,
            sr=sr,
        )

    if kind == "waifu_ara":
        # Sultry, teasing two-syllable "Ara~ ara~"
        return _synth_vocal_utterance(
            0.60,
            f0_knots=[(0.0, 290), (0.22, 330), (0.42, 265), (0.55, 250), (0.76, 315), (1.0, 260)],
            f1_knots=[(0.0, 820), (0.24, 760), (0.46, 520), (0.64, 830), (1.0, 790)],
            f2_knots=[(0.0, 1480), (0.24, 1520), (0.46, 1420), (0.64, 1500), (1.0, 1440)],
            f3_knots=[(0.0, 2860), (1.0, 2800)],
            amp_knots=[
                (0.0, 0.05),
                (0.10, 0.92),
                (0.36, 0.72),
                (0.48, 0.32),
                (0.66, 0.98),
                (0.88, 0.76),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.32), (0.16, 0.22), (0.48, 0.28), (0.86, 0.26), (1.0, 0.44)],
            vibrato_hz=4.8,
            vibrato_cents=22.0,
            seed=108,
            sr=sr,
        )

    if kind == "waifu_mmm":
        # Warm, purring, contented "Mmmm~" hum with soft breathy sigh
        return _synth_vocal_utterance(
            0.52,
            f0_knots=[(0.0, 255), (0.30, 285), (0.65, 275), (1.0, 242)],
            f1_knots=[(0.0, 275), (0.50, 290), (1.0, 270)],
            f2_knots=[(0.0, 1180), (0.50, 1240), (1.0, 1140)],
            f3_knots=[(0.0, 2560), (1.0, 2500)],
            amp_knots=[(0.0, 0.04), (0.14, 0.94), (0.70, 0.88), (1.0, 0.0)],
            nasal_knots=[(0.0, 0.92), (0.75, 0.88), (1.0, 0.75)],
            breath_knots=[(0.0, 0.28), (0.20, 0.18), (0.82, 0.26), (1.0, 0.44)],
            vibrato_hz=4.6,
            vibrato_cents=20.0,
            seed=109,
            sr=sr,
        )

    if kind == "waifu_error":
        # Soft, pouting, breathy "Uuu... ahh..." on errors
        return _synth_vocal_utterance(
            0.56,
            f0_knots=[(0.0, 305), (0.24, 285), (0.45, 245), (0.64, 265), (0.88, 222), (1.0, 205)],
            f1_knots=[(0.0, 370), (0.45, 235), (0.64, 360), (1.0, 330)],
            f2_knots=[(0.0, 960), (0.45, 580), (0.64, 920), (1.0, 840)],
            f3_knots=[(0.0, 2650), (1.0, 2540)],
            amp_knots=[
                (0.0, 0.0),
                (0.10, 0.90),
                (0.34, 0.82),
                (0.45, 0.34),
                (0.62, 0.94),
                (0.86, 0.72),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.30), (0.50, 0.22), (1.0, 0.42)],
            vibrato_hz=5.8,
            vibrato_cents=24.0,
            seed=107,
            sr=sr,
        )

    # Fallback: classic UwU~
    return _synth_waifu_voice("waifu_uwu", sr=sr)


# ---------------------------------------------------------------------------
# Supporting CRT, Windows XP & Hardware Synthesizers
# ---------------------------------------------------------------------------


def _synth_crt_room_bed(
    n_samples: int,
    *,
    crt_enabled: bool = True,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm, low-level 2000s beige PC tower fan & CRT mains transformer room bed."""
    rng = np.random.default_rng(20011025)
    t = np.arange(n_samples, dtype=np.float64) / sr

    fan_l = _fft_bandpass(_pink_noise(n_samples, rng, sr), sr, 120.0, 620.0, order=1.8)
    fan_r = _fft_bandpass(_pink_noise(n_samples, rng, sr), sr, 130.0, 600.0, order=1.8)
    bed = np.zeros((n_samples, 2), dtype=np.float64)
    bed[:, 0] = fan_l * 0.015
    bed[:, 1] = fan_r * 0.015

    if crt_enabled:
        breath = 1.0 + 0.06 * np.sin(2.0 * math.pi * 0.35 * t)
        hum = (
            0.008 * np.sin(2.0 * math.pi * 50.0 * t)
            + 0.004 * np.sin(2.0 * math.pi * 100.0 * t + 0.4)
            + 0.0016 * np.sin(2.0 * math.pi * 150.0 * t + 1.1)
        ) * breath
        bed[:, 0] += hum
        bed[:, 1] += hum

    return bed


def _synth_crt_degauss(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Iconic beige CRT monitor power-button click + magnetic degauss 'BZZZ-wumm' thump."""
    dur = 0.28
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(1999)

    clunk_n = int(0.022 * sr)
    clunk_t = np.arange(clunk_n, dtype=np.float64) / sr
    clunk_noise = _fft_bandpass(rng.standard_normal(clunk_n), sr, 700.0, 3200.0)
    clunk = (
        clunk_noise * np.exp(-clunk_t / 0.004) * 0.45
        + np.sin(2.0 * math.pi * 320.0 * clunk_t) * np.exp(-clunk_t / 0.007) * 0.55
    )

    atk = np.minimum(1.0, t / 0.008)
    coil_env = atk * np.exp(-t / 0.072)
    freq_drop = 50.0 + 18.0 * np.exp(-t / 0.04)
    phase = 2.0 * math.pi * np.cumsum(freq_drop) / sr
    coil = (
        0.58 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase + 0.3)
        + 0.16 * np.sin(3.0 * phase + 0.9)
        + 0.09 * np.sin(5.0 * phase)
    ) * coil_env

    spring_env = atk * np.exp(-t / 0.052)
    spring = (
        0.14 * np.sin(2.0 * math.pi * 540.0 * t)
        + 0.08 * np.sin(2.0 * math.pi * 830.0 * t)
    ) * spring_env

    sig = coil + spring
    sig[:clunk_n] += clunk * 0.65
    tail = int(0.024 * sr)
    sig[-tail:] *= np.linspace(1.0, 0.0, tail)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _epiano_note(
    freq_hz: float,
    dur_s: float,
    *,
    sr: int = SAMPLE_RATE,
    brightness: float = 0.55,
    detune_cents: float = 3.2,
) -> np.ndarray:
    """Lush stereo Rhodes/DX7 electric-piano + crystalline bell note (2000s XP palette)."""
    n = max(64, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr

    det_ratio = 2.0 ** (detune_cents / 1200.0)
    out = np.zeros((n, 2), dtype=np.float64)

    body_env = _env_ad(n, attack_s=0.006, decay_tau_s=dur_s * 0.42, sr=sr)
    fm_env = np.exp(-t / 0.065)
    tine_env = np.exp(-t / 0.028)

    for ch, ratio in enumerate((1.0 / det_ratio, det_ratio)):
        f = freq_hz * ratio
        mod = (brightness * 0.65) * fm_env * np.sin(2.0 * math.pi * (2.0 * f) * t)
        carrier = np.sin(2.0 * math.pi * f * t + mod)
        harm2 = 0.24 * np.sin(2.0 * math.pi * 2.0 * f * t) * np.exp(-t / (dur_s * 0.24))
        harm3 = 0.09 * np.sin(2.0 * math.pi * 3.0 * f * t) * np.exp(-t / (dur_s * 0.14))
        tine = 0.11 * brightness * np.sin(2.0 * math.pi * 7.0 * f * t) * tine_env
        out[:, ch] = (carrier + harm2 + harm3 + tine) * body_env

    return out


def _synth_xp_startup_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Warm, shimmering 4-note Eb-maj9 arpeggio evoking the 2001 Windows XP desktop chime."""
    dur = 1.00
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    notes = (
        (0.000, 311.13, 0.74, 0.55, 0.55),  # Eb4
        (0.000, 155.56, 0.66, 0.25, 0.24),  # Eb3 warm pad
        (0.085, 466.16, 0.70, 0.62, 0.58),  # Bb4
        (0.172, 698.46, 0.72, 0.72, 0.60),  # F5
        (0.262, 783.99, 0.72, 0.75, 0.56),  # G5
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=3.5)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)

    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_xp_error_chord(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Classic Windows XP Critical Stop / Error unmistakable hollow low-mid chord."""
    dur = 0.40
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    env = _env_ad(n, attack_s=0.004, decay_tau_s=0.11, sr=sr)

    freqs = (174.61, 207.65, 246.94, 293.66, 349.23)
    amps = (0.42, 0.36, 0.34, 0.32, 0.24)
    mono = np.zeros(n, dtype=np.float64)
    for f, a in zip(freqs, amps):
        mono += a * (
            np.sin(2.0 * math.pi * f * t)
            + 0.42 * np.sin(2.0 * math.pi * 2.0 * f * t) * np.exp(-t / 0.085)
            + 0.24 * np.sin(2.0 * math.pi * 3.0 * f * t) * np.exp(-t / 0.045)
        )
    mono = _fft_lowpass(mono * env, sr, 2100.0, order=2.0)
    stereo = np.column_stack((mono, np.roll(mono, 11)))
    peak = float(np.max(np.abs(stereo)))
    return stereo / peak if peak > 1e-9 else stereo


def _synth_xp_nav_click(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Iconic crisp woody Windows XP Explorer 'Start Navigation' click."""
    dur = 0.032
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(2001)

    wood = (
        0.65 * np.sin(2.0 * math.pi * 1580.0 * t) * np.exp(-t / 0.0045)
        + 0.45 * np.sin(2.0 * math.pi * 2950.0 * t) * np.exp(-t / 0.0028)
        + 0.25 * np.sin(2.0 * math.pi * 760.0 * t) * np.exp(-t / 0.0055)
    )
    snap = _fft_bandpass(rng.standard_normal(n), sr, 1800.0, 5600.0) * np.exp(-t / 0.0022)
    sig = wood + snap * 0.38
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_xp_balloon_pop(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Subtle bubbly Windows XP taskbar notification balloon pop."""
    dur = 0.080
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr

    f_inst = 390.0 + 520.0 * (1.0 - np.exp(-t / 0.018))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
    env = _env_ad(n, attack_s=0.003, decay_tau_s=0.020, sr=sr)
    bubble = (np.sin(phase) + 0.16 * np.sin(2.0 * phase)) * env
    peak = float(np.max(np.abs(bubble)))
    return bubble / peak if peak > 1e-9 else bubble


def _synth_xp_tada_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Bright ascending 3-note crystalline completion chime (Bb4 -> Eb5 -> G5)."""
    dur = 0.70
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    notes = (
        (0.000, 466.16, 0.42, 0.70, 0.48),
        (0.075, 622.25, 0.48, 0.78, 0.56),
        (0.155, 783.99, 0.54, 0.85, 0.62),
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=4.0)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)
    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_mouse_click(*, press: bool = True, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Authentic tactile beige-mouse Omron microswitch click (press down / spring up)."""
    dur = 0.022 if press else 0.016
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(4201 if press else 4202)

    if press:
        snap = _fft_bandpass(rng.standard_normal(n), sr, 2400.0, 7200.0) * np.exp(-t / 0.0018)
        shell = (
            0.55 * np.sin(2.0 * math.pi * 1120.0 * t) * np.exp(-t / 0.0038)
            + 0.42 * np.sin(2.0 * math.pi * 2480.0 * t) * np.exp(-t / 0.0024)
        )
        sig = snap * 0.75 + shell * 0.55
    else:
        snap = _fft_bandpass(rng.standard_normal(n), sr, 3400.0, 8600.0) * np.exp(-t / 0.0014)
        shell = 0.45 * np.sin(2.0 * math.pi * 3150.0 * t) * np.exp(-t / 0.0020)
        sig = snap * 0.65 + shell * 0.40

    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_mouse_pad_swish(
    duration_s: float,
    *,
    seed: int = 101,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Soft tactile swish of a vintage beige ball-mouse gliding across a cloth desk pad."""
    dur = max(0.08, min(1.5, duration_s))
    n = int(dur * sr)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    speed_env = np.sin(math.pi * t) ** 1.45
    tex = _fft_bandpass(rng.standard_normal(n), sr, 480.0, 1650.0, order=2.0)
    roller = 0.86 + 0.14 * np.sin(2.0 * math.pi * 26.0 * (t * dur))
    sig = tex * speed_env * roller
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_scroll_tick(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Crisp subtle plastic scroll-wheel / scrollbar drag ratchet tick."""
    dur = 0.018
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(707)
    p = max(0.75, min(1.35, float(pitch)))

    tick = (
        0.60 * np.sin(2.0 * math.pi * (1750.0 * p) * t) * np.exp(-t / 0.0026)
        + 0.35 * np.sin(2.0 * math.pi * (920.0 * p) * t) * np.exp(-t / 0.0035)
    )
    grit = _fft_bandpass(rng.standard_normal(n), sr, 1800.0 * p, 4800.0 * p) * np.exp(-t / 0.0018)
    sig = tick + grit * 0.35
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_hdd_seek_burst(
    duration_s: float = 0.24,
    *,
    seed: int = 808,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Nostalgic 2000s 7200 RPM IDE hard-drive actuator seek chatter burst."""
    dur = max(0.10, min(0.65, duration_s))
    n = int(dur * sr)
    buf = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    t_cur = 0.006
    while t_cur < dur - 0.025:
        c_len = int(0.016 * sr)
        tc = np.arange(c_len, dtype=np.float64) / sr
        f_body = float(rng.uniform(420.0, 680.0))
        f_tap = float(rng.uniform(1350.0, 2150.0))
        tap = (
            0.55 * np.sin(2.0 * math.pi * f_body * tc) * np.exp(-tc / 0.0032)
            + 0.35 * np.sin(2.0 * math.pi * f_tap * tc) * np.exp(-tc / 0.0016)
            + 0.35 * _fft_bandpass(rng.standard_normal(c_len), sr, 500.0, 2400.0) * np.exp(-tc / 0.0022)
        )
        amp = float(rng.uniform(0.55, 1.0))
        idx = int(t_cur * sr)
        end = min(n, idx + c_len)
        buf[idx:end] += tap[: end - idx] * amp
        t_cur += float(rng.uniform(0.026, 0.068))

    buf = _fft_lowpass(buf, sr, 2600.0, order=1.8)
    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


# ---------------------------------------------------------------------------
# Storyboard -> SoundEvent Timeline Extraction (Waifu UwU/Nyaa/OwO Hero Mix!)
# ---------------------------------------------------------------------------


_WAIFU_EVENT_KINDS = frozenset(
    {
        "waifu_uwu",
        "waifu_owo",
        "waifu_nyaa",
        "waifu_hai",
        "waifu_kyaa",
        "waifu_ehehe",
        "waifu_ara",
        "waifu_mmm",
        "waifu_error",
    }
)


def _screen_x_to_pan(cursor_pos: tuple[int, int] | None, screen_w: int) -> float:
    if cursor_pos is None or screen_w <= 0:
        return 0.0
    norm = (cursor_pos[0] / float(screen_w)) * 2.0 - 1.0
    return max(-0.42, min(0.42, norm * 0.42))


def extract_sound_events(
    keyframes: Sequence[Any],
    frame_starts_s: Sequence[float],
    total_duration_s: float,
    *,
    crt_enabled: bool = True,
    is_error: bool = False,
    waifu_enabled: bool = True,
    screen_w: int = 858,
) -> list[SoundEvent]:
    """Extract frame-accurate cues with the anime waifu's UwU/Nyaa/OwO vocals as main & loudest."""
    events: list[SoundEvent] = []
    if not keyframes or not frame_starts_s:
        return events

    # Subtle background CRT power-on + IDE drive seek
    if crt_enabled:
        events.append(SoundEvent(time_s=0.0, kind="crt_degauss", pan=0.0, gain=0.14))
    events.append(SoundEvent(time_s=0.04, kind="hdd_seek", pan=-0.22, gain=0.08, duration_s=0.22))

    # Supporting XP chime + HERO opening waifu vocalization!
    last_waifu_t = -1.0
    if is_error:
        events.append(SoundEvent(time_s=0.10, kind="xp_error", pan=0.0, gain=0.30))
        if waifu_enabled:
            events.append(SoundEvent(time_s=0.26, kind="waifu_error", pan=0.14, gain=1.00))
            last_waifu_t = 0.26
    else:
        events.append(SoundEvent(time_s=0.05, kind="xp_startup", pan=0.0, gain=0.24))
        if waifu_enabled:
            # Iconic opening "UwU~!" right as the desktop wakes up!
            events.append(SoundEvent(time_s=0.22, kind="waifu_uwu", pan=0.14, gain=1.00))
            last_waifu_t = 0.22

    n = min(len(keyframes), len(frame_starts_s))
    last_balloon_t = -1.0
    last_scroll_tick_t = -1.0
    last_hdd_scroll_t = -1.0
    last_step_t = -1.0
    gallery_click_idx = 0
    scroll_voice_idx = 0
    point_voice_idx = 0

    glide_start_t: float | None = None
    glide_dist = 0.0

    def _emit_waifu(t_pos: float, kind: str, gain: float = 0.96, min_gap: float = 0.42) -> bool:
        nonlocal last_waifu_t
        if not waifu_enabled:
            return False
        if (t_pos - last_waifu_t) < min_gap:
            return False
        events.append(SoundEvent(time_s=t_pos, kind=kind, pan=0.14, gain=gain))
        last_waifu_t = t_pos
        return True

    for i in range(n):
        kf = keyframes[i]
        t = float(frame_starts_s[i])
        prev = keyframes[i - 1] if i > 0 else None
        next_t = float(frame_starts_s[i + 1]) if i + 1 < n else total_duration_s
        pan_cur = _screen_x_to_pan(getattr(kf, "cursor_pos", None), screen_w)
        emitted_waifu = False

        # --- Cursor glide swish (subtle supporting hardware sound) ---
        moved_dist = 0.0
        if prev is not None and kf.cursor_pos is not None and prev.cursor_pos is not None:
            moved_dist = math.hypot(
                kf.cursor_pos[0] - prev.cursor_pos[0],
                kf.cursor_pos[1] - prev.cursor_pos[1],
            )
        is_gliding = moved_dist >= 2.5 and not kf.scrollbar_pressed

        if is_gliding:
            if glide_start_t is None:
                glide_start_t = float(frame_starts_s[i - 1]) if i > 0 else t
                glide_dist = moved_dist
            else:
                glide_dist += moved_dist
        elif glide_start_t is not None:
            glide_dur = max(0.08, t - glide_start_t)
            if glide_dist >= 18.0:
                swish_gain = min(0.055, 0.028 + glide_dist / 8500.0)
                events.append(
                    SoundEvent(
                        time_s=glide_start_t,
                        kind="mouse_glide",
                        pan=0.26 if waifu_enabled else pan_cur,
                        gain=swish_gain,
                        duration_s=glide_dur,
                    )
                )
            glide_start_t = None
            glide_dist = 0.0

        # --- Close old window [X] click & desktop icon double-click launch ---
        if getattr(kf, "close_pressed", False) and (prev is None or not getattr(prev, "close_pressed", False)):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.22))
            events.append(SoundEvent(time_s=t + 0.015, kind="xp_nav_click", pan=pan_cur, gain=0.20))

        if getattr(kf, "selected_icon_id", None) and (
            prev is None or getattr(prev, "selected_icon_id", None) != getattr(kf, "selected_icon_id", None)
        ):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.22))
            events.append(SoundEvent(time_s=t + 0.055, kind="mouse_up", pan=pan_cur, gain=0.14))
            events.append(SoundEvent(time_s=t + 0.11, kind="mouse_down", pan=pan_cur, gain=0.24))
            events.append(SoundEvent(time_s=t + 0.125, kind="xp_nav_click", pan=pan_cur, gain=0.22))
            events.append(SoundEvent(time_s=t + 0.14, kind="hdd_seek", pan=-0.20, gain=0.09, duration_s=0.18))

        # --- Soft waifu footstep taps while walking across the desktop ---
        cur_wx = getattr(kf, "waifu_x", None)
        prev_wx = getattr(prev, "waifu_x", None) if prev is not None else None
        if cur_wx is not None and prev_wx is not None and abs(cur_wx - prev_wx) >= 14:
            if (t - last_step_t) >= 0.16:
                w_pan = _screen_x_to_pan((cur_wx, 0), screen_w)
                events.append(SoundEvent(time_s=t, kind="scroll_tick", pan=w_pan, gain=0.055, pitch=1.35))
                last_step_t = t

        # --- Picture & Fax Viewer click + cute anime reaction ("Hai~!", "Nyaa~!", "OwO?!") ---
        if kf.gallery_pressed and (prev is None or prev.gallery_pressed != kf.gallery_pressed):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.22))
            events.append(SoundEvent(time_s=t + 0.012, kind="xp_nav_click", pan=pan_cur, gain=0.20))
            click_kind = ("waifu_hai", "waifu_nyaa", "waifu_ara", "waifu_mmm", "waifu_uwu")[
                gallery_click_idx % 5
            ]
            gallery_click_idx += 1
            if _emit_waifu(t + 0.02, click_kind, gain=0.95, min_gap=0.38):
                emitted_waifu = True

        if prev is not None and kf.photo_index != prev.photo_index:
            events.append(SoundEvent(time_s=t, kind="mouse_up", pan=pan_cur, gain=0.14))
            events.append(
                SoundEvent(
                    time_s=t + 0.018,
                    kind="hdd_seek",
                    pan=-0.20,
                    gain=0.08,
                    duration_s=0.15,
                )
            )
            # Present the newly revealed photo with "OwO?!" or "Nyaa~!"
            if kf.waifu_pose == "point":
                present_kind = "waifu_owo" if (kf.photo_index % 2 == 1) else "waifu_nyaa"
                if _emit_waifu(t + 0.42, present_kind, gain=0.96, min_gap=0.40):
                    emitted_waifu = True

        # --- Luna vertical scrollbar grab, drag ratchets, and giggling/UwU while working ---
        if kf.scrollbar_pressed and (prev is None or not prev.scrollbar_pressed):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.20))
            last_scroll_tick_t = t - 0.04
            scroll_kind = ("waifu_ehehe", "waifu_uwu", "waifu_nyaa")[scroll_voice_idx % 3]
            scroll_voice_idx += 1
            if _emit_waifu(t + 0.05, scroll_kind, gain=0.94, min_gap=0.55):
                emitted_waifu = True

        if kf.scrollbar_pressed and prev is not None and kf.scroll_y != prev.scroll_y:
            scrolling_up = kf.scroll_y < prev.scroll_y
            if (t - last_scroll_tick_t) >= 0.115:
                pitch = 1.18 if scrolling_up else 0.96
                events.append(
                    SoundEvent(
                        time_s=t,
                        kind="scroll_tick",
                        pan=pan_cur,
                        gain=0.10,
                        pitch=pitch,
                    )
                )
                last_scroll_tick_t = t
            if not scrolling_up and (t - last_hdd_scroll_t) >= 0.85:
                events.append(
                    SoundEvent(
                        time_s=t + 0.02,
                        kind="hdd_seek",
                        pan=-0.22,
                        gain=0.065,
                        duration_s=0.14,
                    )
                )
                last_hdd_scroll_t = t

        if not kf.scrollbar_pressed and prev is not None and prev.scrollbar_pressed:
            events.append(SoundEvent(time_s=t, kind="mouse_up", pan=pan_cur, gain=0.14))

        # --- Waifu finale celebration ("Kyaa~! UwU~!") ---
        if prev is not None and kf.waifu_pose == "happy" and prev.waifu_pose != "happy":
            events.append(SoundEvent(time_s=t, kind="xp_tada", pan=0.0, gain=0.24))
            if _emit_waifu(t + 0.04, "waifu_kyaa", gain=1.00, min_gap=0.30):
                emitted_waifu = True
                # Follow up with a triumphant signature "UwU~!" if timeline allows
                if t + 0.56 < total_duration_s - 0.25:
                    _emit_waifu(t + 0.52, "waifu_uwu", gain=1.00, min_gap=0.40)

        # --- Waifu presenting ("Ara~!" / "Mmh~" / "OwO?!" / "Nyaa~!") ---
        elif (
            prev is not None
            and kf.waifu_pose == "ara"
            and prev.waifu_pose != "ara"
        ):
            if _emit_waifu(t + 0.04, "waifu_ara", gain=0.98, min_gap=0.50):
                emitted_waifu = True
        elif (
            prev is not None
            and kf.waifu_pose == "shy"
            and prev.waifu_pose != "shy"
        ):
            if _emit_waifu(t + 0.04, "waifu_mmm", gain=0.96, min_gap=0.50):
                emitted_waifu = True
        elif (
            prev is not None
            and kf.waifu_pose == "point"
            and prev.waifu_pose != "point"
        ):
            p_kind = ("waifu_ara", "waifu_nyaa", "waifu_owo", "waifu_mmm")[point_voice_idx % 4]
            point_voice_idx += 1
            if _emit_waifu(t + 0.04, p_kind, gain=0.96, min_gap=0.55):
                emitted_waifu = True

        # --- Second shy "OwO?!" reaction on error card when she says "Kokeile uudestaan!" ---
        if (
            is_error
            and prev is not None
            and kf.waifu_speech
            and kf.waifu_speech != prev.waifu_speech
        ):
            if _emit_waifu(t + 0.04, "waifu_owo", gain=0.94, min_gap=0.55):
                emitted_waifu = True

        # --- Subtle XP balloon pop only when she isn't speaking right there ---
        if (
            waifu_enabled
            and not emitted_waifu
            and i > 0
            and kf.waifu_speech
            and prev is not None
            and kf.waifu_speech != prev.waifu_speech
            and "Klik" not in kf.waifu_speech
            and (t - last_balloon_t) >= 0.65
            and (t - last_waifu_t) >= 0.35
        ):
            events.append(SoundEvent(time_s=t, kind="xp_balloon_pop", pan=0.22, gain=0.075))
            last_balloon_t = t

        if i == n - 1 and glide_start_t is not None and glide_dist >= 18.0:
            events.append(
                SoundEvent(
                    time_s=glide_start_t,
                    kind="mouse_glide",
                    pan=0.26 if waifu_enabled else pan_cur,
                    gain=min(0.055, 0.028 + glide_dist / 8500.0),
                    duration_s=max(0.08, next_t - glide_start_t),
                )
            )

    events.sort(key=lambda e: e.time_s)
    return events


# ---------------------------------------------------------------------------
# Full Soundtrack Mixer (Waifu Hero Bus + Sidechain Ducking + WAV Encoder)
# ---------------------------------------------------------------------------


def _smooth_envelope(mono: np.ndarray, window_ms: float = 28.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Fast moving-average amplitude envelope for sidechain ducking."""
    win = max(16, int(round(window_ms * sr / 1000.0)))
    rect = np.abs(mono)
    cs = np.cumsum(np.pad(rect, (win, 0)))
    env = (cs[win:] - cs[:-win]) / float(win)
    peak = float(np.max(env))
    return env / peak if peak > 1e-6 else env


def synthesize_xp_soundtrack(
    keyframes: Sequence[Any],
    frame_starts_s: Sequence[float],
    total_duration_s: float,
    *,
    crt_enabled: bool = True,
    is_error: bool = False,
    waifu_enabled: bool = True,
    screen_w: int = 858,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, list[SoundEvent]]:
    """Synthesize a mastered stereo float64 soundtrack with waifu UwUs as main & loudest."""
    n_samples = max(int(0.25 * sr), int(round(total_duration_s * sr)))
    events = extract_sound_events(
        keyframes,
        frame_starts_s,
        total_duration_s,
        crt_enabled=crt_enabled,
        is_error=is_error,
        waifu_enabled=waifu_enabled,
        screen_w=screen_w,
    )

    # 3-bus architecture: Hardware/CRT bed, Windows XP chimes, and HERO Waifu vocals
    hw_bus = _synth_crt_room_bed(n_samples, crt_enabled=crt_enabled, sr=sr)
    xp_bus = np.zeros((n_samples, 2), dtype=np.float64)
    waifu_bus = np.zeros((n_samples, 2), dtype=np.float64)

    cache: dict[str, np.ndarray] = {}

    def _get(name: str) -> np.ndarray:
        arr = cache.get(name)
        if arr is None:
            if name in _WAIFU_EVENT_KINDS:
                arr = _synth_waifu_voice(name, sr=sr)
            elif name == "crt_degauss":
                arr = _synth_crt_degauss(sr=sr)
            elif name == "xp_startup":
                arr = _synth_xp_startup_chime(sr=sr)
            elif name == "xp_error":
                arr = _synth_xp_error_chord(sr=sr)
            elif name == "xp_nav_click":
                arr = _synth_xp_nav_click(sr=sr)
            elif name == "xp_balloon_pop":
                arr = _synth_xp_balloon_pop(sr=sr)
            elif name == "xp_tada":
                arr = _synth_xp_tada_chime(sr=sr)
            elif name == "mouse_down":
                arr = _synth_mouse_click(press=True, sr=sr)
            elif name == "mouse_up":
                arr = _synth_mouse_click(press=False, sr=sr)
            else:
                arr = np.zeros(0, dtype=np.float64)
            cache[name] = arr
        return arr

    for idx, ev in enumerate(events):
        if ev.kind in _WAIFU_EVENT_KINDS:
            _mix_into(waifu_bus, ev.time_s, _get(ev.kind), gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "mouse_glide":
            sig = _synth_mouse_pad_swish(ev.duration_s or 0.25, seed=300 + idx, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "scroll_tick":
            sig = _synth_scroll_tick(pitch=ev.pitch, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "hdd_seek":
            sig = _synth_hdd_seek_burst(ev.duration_s or 0.20, seed=500 + idx, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind in ("crt_degauss", "mouse_down", "mouse_up"):
            _mix_into(hw_bus, ev.time_s, _get(ev.kind), gain=ev.gain, pan=ev.pan, sr=sr)
        else:
            _mix_into(xp_bus, ev.time_s, _get(ev.kind), gain=ev.gain, pan=ev.pan, sr=sr)

    bg_mix = hw_bus + _apply_stereo_room(xp_bus, sr=sr, wet=0.16)

    if waifu_enabled and float(np.max(np.abs(waifu_bus))) > 1e-6:
        # Subtle sidechain ducking on background XP/CRT sounds when waifu says UwU/Nyaa/OwO!
        waifu_env = _smooth_envelope(0.5 * (waifu_bus[:, 0] + waifu_bus[:, 1]), window_ms=32.0, sr=sr)
        duck = (1.0 - 0.45 * np.minimum(1.0, waifu_env * 2.2))[:, None]
        waifu_polished = _apply_stereo_room(waifu_bus, sr=sr, wet=0.12)
        mix = bg_mix * duck + waifu_polished
    else:
        mix = bg_mix

    # Gentle soft limiter + crisp -1.2 dBFS master leveling so waifu UwUs punch loud & clear
    mix = np.tanh(mix * 1.15) / 1.15
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    target_peak = 0.87 if waifu_enabled else 0.76
    if peak > 1e-6:
        scale = min(2.2, target_peak / peak)
        mix = mix * scale

    fade_in = min(n_samples // 4, int(0.012 * sr))
    fade_out = min(n_samples // 3, int(0.085 * sr))
    if fade_in > 1:
        mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    if fade_out > 1:
        mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]

    return np.clip(mix, -1.0, 1.0), events


def encode_wav_bytes(stereo: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode stereo float array in ``[-1, 1]`` to 16-bit signed PCM WAV bytes."""
    clipped = np.clip(stereo, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    out = BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return out.getvalue()


def build_xp_soundtrack_wav(
    keyframes: Sequence[Any],
    frame_starts_s: Sequence[float],
    total_duration_s: float,
    *,
    crt_enabled: bool = True,
    is_error: bool = False,
    waifu_enabled: bool = True,
    screen_w: int = 858,
    sr: int = SAMPLE_RATE,
) -> bytes:
    """Synthesize and encode the full synchronized Windows XP CRT soundtrack as WAV bytes."""
    stereo, _events = synthesize_xp_soundtrack(
        keyframes,
        frame_starts_s,
        total_duration_s,
        crt_enabled=crt_enabled,
        is_error=is_error,
        waifu_enabled=waifu_enabled,
        screen_w=screen_w,
        sr=sr,
    )
    return encode_wav_bytes(stereo, sr=sr)
