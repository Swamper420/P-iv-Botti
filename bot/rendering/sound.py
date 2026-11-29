"""Zero-dependency procedural audio synthesizer for 4:3 Windows XP CRT desktop videos.

Generates a synchronized 44.1 kHz stereo WAV soundtrack using pure NumPy DSP:
- Hero-level disgustingly sensual, close-mic binaural ASMR 4-formant anime desktop
  waifu vocalizations ("UwU~", "OwO~?", "Nyaa~", "Hai~", "Kyaa~", "Fufufu~",
  "Ara~ ara~", "Mmmm~", pouting "Aaaah...") with vocal fry, feline purr modulation,
  wet lip-parting micro-pops, breathless inhales, and melting exhale sighs
- Supporting late-night slow-jam Windows XP chimes: dripping stereo-tremolo Suitcase
  Rhodes neo-soul chords, smoky tenor saxophone pitch-bend licks, juicy ASMR kiss-pops,
  and velvet finger-snaps
- Plush midnight CRT room bed with warm sub-pad hum, chest-rumbling degauss swells,
  satin-sheets mouse glides, and soft tactile ASMR clicks & purring HDD seeks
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


def _fft_lowshelf(
    x: np.ndarray, sr: int, cutoff_hz: float = 240.0, gain_db: float = 4.5
) -> np.ndarray:
    """Close-mic proximity bass warmth shelf (condenser mic right next to lips)."""
    n = len(x)
    if n < 4 or abs(gain_db) < 1e-3:
        return x.copy()
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(x)
    lin = 10.0 ** (gain_db / 20.0)
    w = 1.0 / (1.0 + (freqs / max(20.0, cutoff_hz)) ** 2)
    shelf = 1.0 + (lin - 1.0) * w
    return np.fft.irfft(spec * shelf, n=n)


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
    tail = min(n // 4, int(0.014 * sr))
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
        p = max(-1.0, min(1.0, float(pan)))
        l_bal = math.cos((p + 1.0) * (math.pi * 0.25)) * math.sqrt(2.0)
        r_bal = math.sin((p + 1.0) * (math.pi * 0.25)) * math.sqrt(2.0)
        bus[start : start + n, 0] += chunk[:, 0] * (gain * l_bal)
        bus[start : start + n, 1] += chunk[:, 1] * (gain * r_bal)
    else:
        p = max(-1.0, min(1.0, float(pan)))
        angle = (p + 1.0) * (math.pi * 0.25)
        l_gain = math.cos(angle) * gain
        r_gain = math.sin(angle) * gain
        bus[start : start + n, 0] += chunk * l_gain
        bus[start : start + n, 1] += chunk * r_gain


def _apply_stereo_room(bus: np.ndarray, sr: int = SAMPLE_RATE, wet: float = 0.24) -> np.ndarray:
    """Add lush, dark velvet-curtain bedroom reverb to a stereo bus without external deps."""
    if bus.shape[0] < 64 or wet <= 0.0:
        return bus
    taps = (
        (23.0, 0.36, 0.28, True),
        (37.0, 0.26, 0.34, False),
        (59.0, 0.22, 0.18, True),
        (89.0, 0.17, 0.21, False),
        (127.0, 0.13, 0.11, True),
        (173.0, 0.09, 0.10, False),
        (229.0, 0.06, 0.07, True),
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
    rev[:, 0] = _fft_lowpass(rev[:, 0], sr, 2500.0, order=1.6)
    rev[:, 1] = _fft_lowpass(rev[:, 1], sr, 2400.0, order=1.6)
    return bus + rev * wet


def _binaural_intimacy(
    mono: np.ndarray,
    *,
    pan_bias: float = 0.18,
    drift_hz: float = 0.55,
    sr: int = SAMPLE_RATE,
    seed: int = 77,
) -> np.ndarray:
    """Wrap a mono close-mic vocal into binaural ear-to-ear ASMR stereo."""
    n = len(mono)
    if n < 16:
        return np.column_stack((mono, mono))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)

    # Slow hypnotic ear-to-ear sway
    sway = np.clip(pan_bias + 0.24 * np.sin(2.0 * math.pi * drift_hz * t + rng.uniform(0, 6.28)), -0.68, 0.68)
    angle = (sway + 1.0) * (math.pi * 0.25)
    l_gain = np.cos(angle) * 1.15
    r_gain = np.sin(angle) * 1.15

    # Subtle interaural time difference (~0.34 ms) for close-to-the-ear binaural presence
    itd = max(1, int(round(0.00034 * sr)))
    left = mono * l_gain
    right = np.roll(mono, itd) * r_gain
    right[:itd] *= np.linspace(0.0, 1.0, itd)

    # Delicate airy high-frequency stereo whisper halo
    air = _fft_bandpass(mono, sr, 2400.0, 5600.0, order=1.5)
    halo_d = max(1, int(round(0.0011 * sr)))
    left = left + np.roll(air, halo_d) * 0.14
    right = right - np.roll(air, halo_d * 2) * 0.14

    stereo = np.column_stack((left, right))
    peak = float(np.max(np.abs(stereo)))
    return stereo / peak if peak > 1e-9 else stereo


# ---------------------------------------------------------------------------
# Hero Disgustingly Sensual Binaural ASMR 4-Formant Waifu Vocal Synthesizer
# ---------------------------------------------------------------------------


def _interp_curve(knots: Sequence[tuple[float, float]], n: int) -> np.ndarray:
    xs = np.array([k[0] for k in knots], dtype=np.float64)
    ys = np.array([k[1] for k in knots], dtype=np.float64)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    return np.interp(u, xs, ys)


def _rosenberg_glottal(phase: np.ndarray, fry: np.ndarray | None = None) -> np.ndarray:
    """Ultra-silky, smoky, breathy glottal pulse with optional sultry vocal fry."""
    p = np.mod(phase / (2.0 * math.pi), 1.0)
    t_open = 0.67
    t_close = 0.93
    g = np.zeros_like(p)
    m1 = p < t_open
    m2 = (p >= t_open) & (p < t_close)
    g[m1] = 0.5 * (1.0 - np.cos(math.pi * p[m1] / t_open))
    g[m2] = np.cos(0.5 * math.pi * (p[m2] - t_open) / (t_close - t_open))
    dg = np.diff(g, prepend=g[0])

    # Plush fundamental + warm 2nd harmonic + gentle breathy glottal closure
    voiced = dg * 2.9 + 0.88 * np.sin(phase) + 0.22 * np.sin(2.0 * phase - 0.35)
    if fry is not None:
        # Subharmonic period-doubling vocal fry for that smoky, creaky bedroom onset/sigh
        sub = 0.5 - 0.5 * np.cos(0.5 * phase)
        voiced = voiced * (1.0 - fry * 0.52 * sub) + (fry * 0.18 * np.sin(0.5 * phase))
    return voiced


def _synth_lip_part_pop(sr: int = SAMPLE_RATE, seed: int = 33) -> np.ndarray:
    """Tiny, intimate wet ASMR lip-parting micro-click before a breathy whisper."""
    n = int(0.018 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)
    f_sweep = 1600.0 + 1800.0 * np.exp(-t / 0.0025)
    ph = 2.0 * math.pi * np.cumsum(f_sweep) / sr
    pop = np.sin(ph) * np.exp(-t / 0.0024) * 0.65
    wet = _fft_bandpass(rng.standard_normal(n), sr, 2400.0, 5800.0) * np.exp(-t / 0.0028) * 0.45
    sig = pop + wet
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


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
    fry_knots: Sequence[tuple[float, float]] | None = None,
    purr_hz: float = 0.0,
    purr_depth: float = 0.0,
    lip_pop: bool = True,
    inhale_s: float = 0.065,
    exhale_s: float = 0.14,
    burst_ms: float | None = None,
    burst_hz: float = 2300.0,
    vibrato_hz: float = 4.4,
    vibrato_cents: float = 30.0,
    pan_bias: float = 0.16,
    seed: int = 1,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Vectorized Hann-OLA close-mic binaural ASMR 4-formant sensual vocal synthesizer."""
    n = max(1024, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)

    f0 = _interp_curve(f0_knots, n)
    # Slow, blooming, languid vibrato + tiny organic micro-drift
    vib_depth = (2.0 ** (vibrato_cents / 1200.0) - 1.0) * np.minimum(1.0, (t / 0.16) ** 1.3)
    f0_vib = f0 * (1.0 + vib_depth * np.sin(2.0 * math.pi * vibrato_hz * t))
    if purr_hz > 0.0 and purr_depth > 0.0:
        f0_vib = f0_vib * (1.0 + 0.012 * purr_depth * np.sin(2.0 * math.pi * purr_hz * t))
    phase = 2.0 * math.pi * np.cumsum(f0_vib) / sr

    fry = _interp_curve(fry_knots, n) if fry_knots else _interp_curve(
        [(0.0, 0.55), (0.16, 0.12), (0.72, 0.10), (0.90, 0.48), (1.0, 0.62)], n
    )
    voiced = _rosenberg_glottal(phase, fry=fry)

    if purr_hz > 0.0 and purr_depth > 0.0:
        # Velvety feline purr flutter through the vocal cords
        purr_mod = 1.0 - purr_depth * (0.5 - 0.5 * np.sin(2.0 * math.pi * purr_hz * t))
        voiced = voiced * purr_mod

    # Silky pink-colored breath excitation (much more velvety than harsh white noise)
    breath_noise = _pink_noise(n, rng, sr) * 0.72 + _fft_bandpass(
        rng.standard_normal(n), sr, 1800.0, 5600.0, order=1.5
    ) * 0.34
    breath = _interp_curve(breath_knots, n) if breath_knots else np.full(n, 0.28)
    amp = _interp_curve(amp_knots, n)
    voice_weight = np.clip(1.0 - breath * 0.78, 0.08, 1.0)
    exc = voiced * voice_weight + breath_noise * breath * 1.15

    if burst_ms is not None:
        bn = int(0.022 * sr)
        b0 = int(burst_ms * sr / 1000.0)
        if 0 <= b0 and b0 + bn < n:
            tb = np.arange(bn, dtype=np.float64) / sr
            b_noise = rng.standard_normal(bn) * np.exp(-tb / 0.0042)
            freqs_b = np.fft.rfftfreq(bn, 1.0 / sr)
            spec_b = np.fft.rfft(b_noise)
            bp = 1.0 / np.sqrt(1.0 + ((freqs_b - burst_hz) / 550.0) ** 2)
            exc[b0 : b0 + bn] += np.fft.irfft(spec_b * bp, n=bn) * 2.1

    # Vectorized Overlap-Add STFT time-varying cascade 4-formant vocal tract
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
    f4 = np.full_like(f3, 4150.0)
    nasal = (
        np.interp(centers, [k[0] for k in nasal_knots], [k[1] for k in nasal_knots])[:, None]
        if nasal_knots
        else np.zeros_like(f1)
    )

    def _res(f: np.ndarray, f0_c: np.ndarray | float, bw: float) -> np.ndarray:
        return (f0_c ** 2) / np.sqrt((f0_c ** 2 - f ** 2) ** 2 + (bw * f) ** 2 + 1e-6)

    H = (
        _res(freqs, f1, 108.0)
        * _res(freqs, f2, 168.0)
        * _res(freqs, f3, 260.0)
        * _res(freqs, f4, 420.0)
    )
    if nasal_knots:
        H_nasal = _res(freqs, 275.0, 88.0) * (0.38 + 0.62 * _res(freqs, 2150.0, 290.0))
        H = (1.0 - nasal) * H + nasal * H_nasal * 3.1

    # Smoky low-mid warmth + silky condenser-mic "whisper air" sheen around 3.6 kHz
    tilt = 1.0 / np.sqrt(1.0 + (freqs / 1450.0) ** 2)
    air_sheen = 1.0 + 0.34 * np.exp(-0.5 * ((freqs - 3650.0) / 1150.0) ** 2)
    lp = 1.0 / np.sqrt(1.0 + (freqs / 5200.0) ** 6)
    hp = 1.0 / np.sqrt(1.0 + (125.0 / np.maximum(freqs, 1.0)) ** 4)
    hp[:, 0] = 0.0
    H = H * tilt * air_sheen * lp * hp
    H = H / (np.sqrt(np.mean(H ** 2, axis=1, keepdims=True)) + 1e-6)

    out_frames = np.fft.irfft(spec * H, n=win_len, axis=1) * win[None, :]
    out_pad = np.zeros(len(exc_pad), dtype=np.float64)
    win_sum = np.zeros(len(exc_pad), dtype=np.float64)
    for i_f in range(n_frames):
        s0 = i_f * hop
        out_pad[s0 : s0 + win_len] += out_frames[i_f]
        win_sum[s0 : s0 + win_len] += win ** 2

    core = out_pad[pad : pad + n] / np.maximum(win_sum[pad : pad + n], 1e-6)
    core = core * amp
    core = _fft_lowshelf(core, sr, cutoff_hz=255.0, gain_db=5.0)

    # Layer intimate pre-inhale gasp + wet lip-parting pop + trailing breathless sigh
    n_in = max(0, int(round(inhale_s * sr)))
    n_ex = max(0, int(round(exhale_s * sr)))
    total_n = n_in + n + n_ex
    full = np.zeros(total_n, dtype=np.float64)

    if n_in > 32:
        t_in = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
        inhale_env = np.sin(math.pi * t_in) ** 1.6
        inhale_air = _fft_bandpass(_pink_noise(n_in, rng, sr), sr, 950.0, 4400.0, order=1.5)
        full[:n_in] += inhale_air * inhale_env * 0.24
        if lip_pop:
            pop = _synth_lip_part_pop(sr=sr, seed=seed + 500)
            p0 = max(0, n_in - len(pop) // 2)
            p1 = min(total_n, p0 + len(pop))
            full[p0:p1] += pop[: p1 - p0] * 0.22

    # Overlap core smoothly over the end of inhale
    full[n_in : n_in + n] += core

    if n_ex > 32:
        t_ex = np.linspace(0.0, 1.0, n_ex, dtype=np.float64)
        sigh_env = (1.0 - t_ex) ** 1.65 * np.minimum(1.0, t_ex * 7.0)
        sigh_air = _fft_bandpass(_pink_noise(n_ex, rng, sr), sr, 620.0, 3900.0, order=1.4)
        # Blend sigh starting slightly before the vowel ends for a seamless breathless melt
        ex_start = max(0, n_in + n - int(0.055 * sr))
        ex_end = min(total_n, ex_start + n_ex)
        full[ex_start:ex_end] += sigh_air[: ex_end - ex_start] * sigh_env[: ex_end - ex_start] * 0.32

    fi = min(total_n // 8, int(0.014 * sr))
    fo = min(total_n // 4, int(0.042 * sr))
    full[:fi] *= np.linspace(0.0, 1.0, fi)
    full[-fo:] *= np.linspace(1.0, 0.0, fo)

    # Gentle warm tube compression on the vocal itself so whispers & sighs stay lush
    full = np.tanh(full * 1.35) / 1.35
    peak = float(np.max(np.abs(full)))
    if peak > 1e-9:
        full = full / peak

    return _binaural_intimacy(full, pan_bias=pan_bias, drift_hz=0.62, sr=sr, seed=seed + 900)


def _synth_waifu_voice(kind: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize disgustingly sensual, smoky, binaural close-mic anime waifu vocals."""
    if kind == "waifu_uwu":
        # Melting, breathy, smoky "Hhh... Uuu~wuuu... ahh~" with vocal fry & purr
        return _synth_vocal_utterance(
            0.70,
            f0_knots=[(0.0, 232), (0.24, 212), (0.42, 188), (0.64, 268), (0.84, 242), (1.0, 198)],
            f1_knots=[(0.0, 340), (0.26, 320), (0.42, 220), (0.60, 360), (0.86, 460), (1.0, 420)],
            f2_knots=[(0.0, 920), (0.26, 840), (0.42, 550), (0.60, 980), (0.86, 1180), (1.0, 1020)],
            f3_knots=[(0.0, 2580), (0.42, 2360), (1.0, 2660)],
            amp_knots=[
                (0.0, 0.06),
                (0.12, 0.90),
                (0.32, 0.84),
                (0.44, 0.36),
                (0.62, 1.0),
                (0.84, 0.78),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.46), (0.16, 0.28), (0.44, 0.24), (0.80, 0.38), (1.0, 0.62)],
            fry_knots=[(0.0, 0.68), (0.18, 0.16), (0.44, 0.34), (0.82, 0.42), (1.0, 0.72)],
            purr_hz=26.0,
            purr_depth=0.22,
            inhale_s=0.070,
            exhale_s=0.16,
            vibrato_hz=4.3,
            vibrato_cents=34.0,
            pan_bias=0.22,
            seed=101,
            sr=sr,
        )

    if kind == "waifu_owo":
        # Teasing, sultry, coy rising-and-melting "Oooo~wooo~?"
        return _synth_vocal_utterance(
            0.66,
            f0_knots=[(0.0, 222), (0.24, 206), (0.42, 188), (0.66, 262), (0.86, 298), (1.0, 272)],
            f1_knots=[(0.0, 505), (0.26, 480), (0.42, 230), (0.62, 535), (1.0, 500)],
            f2_knots=[(0.0, 990), (0.26, 940), (0.42, 560), (0.62, 1020), (1.0, 960)],
            f3_knots=[(0.0, 2660), (0.42, 2420), (1.0, 2720)],
            amp_knots=[
                (0.0, 0.06),
                (0.12, 0.88),
                (0.30, 0.80),
                (0.43, 0.34),
                (0.62, 1.0),
                (0.86, 0.82),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.42), (0.16, 0.26), (0.82, 0.36), (1.0, 0.56)],
            fry_knots=[(0.0, 0.60), (0.20, 0.14), (0.84, 0.32), (1.0, 0.58)],
            inhale_s=0.060,
            exhale_s=0.14,
            vibrato_hz=4.5,
            vibrato_cents=30.0,
            pan_bias=-0.20,
            seed=102,
            sr=sr,
        )

    if kind == "waifu_nyaa":
        # Deeply purring, drawn-out bedroom "Nyaaaahhh~" sigh
        return _synth_vocal_utterance(
            0.74,
            f0_knots=[(0.0, 218), (0.18, 248), (0.38, 286), (0.62, 268), (0.84, 216), (1.0, 186)],
            f1_knots=[(0.0, 275), (0.18, 305), (0.36, 820), (0.82, 850), (1.0, 760)],
            f2_knots=[(0.0, 1920), (0.20, 2560), (0.38, 1460), (0.82, 1400), (1.0, 1320)],
            f3_knots=[(0.0, 2700), (0.20, 3180), (0.40, 2880), (1.0, 2800)],
            amp_knots=[
                (0.0, 0.0),
                (0.08, 0.62),
                (0.20, 0.82),
                (0.36, 1.0),
                (0.78, 0.82),
                (1.0, 0.0),
            ],
            nasal_knots=[(0.0, 0.95), (0.18, 0.80), (0.28, 0.0), (1.0, 0.0)],
            breath_knots=[(0.0, 0.24), (0.28, 0.30), (0.76, 0.44), (1.0, 0.66)],
            fry_knots=[(0.0, 0.42), (0.24, 0.14), (0.76, 0.46), (1.0, 0.78)],
            purr_hz=25.5,
            purr_depth=0.36,
            inhale_s=0.065,
            exhale_s=0.18,
            vibrato_hz=4.2,
            vibrato_cents=36.0,
            pan_bias=0.26,
            seed=103,
            sr=sr,
        )

    if kind == "waifu_hai":
        # Close-mic whispered, breathless "Hhh... haiii~"
        return _synth_vocal_utterance(
            0.56,
            f0_knots=[(0.0, 232), (0.24, 248), (0.56, 278), (0.84, 260), (1.0, 218)],
            f1_knots=[(0.0, 810), (0.42, 825), (0.68, 345), (1.0, 325)],
            f2_knots=[(0.0, 1480), (0.42, 1520), (0.68, 2480), (1.0, 2540)],
            f3_knots=[(0.0, 2880), (0.68, 3180), (1.0, 3220)],
            amp_knots=[
                (0.0, 0.0),
                (0.10, 0.68),
                (0.24, 0.96),
                (0.56, 1.0),
                (0.84, 0.78),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.96), (0.20, 0.78), (0.30, 0.34), (0.82, 0.42), (1.0, 0.64)],
            fry_knots=[(0.0, 0.30), (0.32, 0.16), (0.82, 0.44), (1.0, 0.68)],
            inhale_s=0.055,
            exhale_s=0.15,
            vibrato_hz=4.3,
            vibrato_cents=26.0,
            pan_bias=-0.18,
            seed=104,
            sr=sr,
        )

    if kind == "waifu_kyaa":
        # Breathless, swooning "Ahh~ kyaaaah~" gasp into a melting vibrato sigh
        return _synth_vocal_utterance(
            0.68,
            f0_knots=[(0.0, 248), (0.16, 288), (0.36, 336), (0.62, 292), (0.84, 236), (1.0, 198)],
            f1_knots=[(0.0, 315), (0.15, 345), (0.34, 860), (0.82, 820), (1.0, 740)],
            f2_knots=[(0.0, 2380), (0.15, 2580), (0.36, 1480), (1.0, 1380)],
            f3_knots=[(0.0, 3080), (0.36, 2880), (1.0, 2780)],
            amp_knots=[
                (0.0, 0.0),
                (0.06, 0.60),
                (0.16, 0.90),
                (0.32, 1.0),
                (0.78, 0.80),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.92), (0.14, 0.70), (0.24, 0.28), (0.78, 0.42), (1.0, 0.64)],
            fry_knots=[(0.0, 0.28), (0.30, 0.12), (0.78, 0.48), (1.0, 0.74)],
            burst_ms=11.0,
            burst_hz=2150.0,
            inhale_s=0.080,
            exhale_s=0.18,
            vibrato_hz=4.6,
            vibrato_cents=34.0,
            pan_bias=0.14,
            seed=105,
            sr=sr,
        )

    if kind == "waifu_ehehe":
        # Sultry, breathy, throaty "Fufufu~ / Mmm-hehe~" bedroom chuckle
        return _synth_vocal_utterance(
            0.70,
            f0_knots=[
                (0.0, 230),
                (0.20, 258),
                (0.34, 224),
                (0.54, 270),
                (0.68, 232),
                (0.86, 276),
                (1.0, 212),
            ],
            f1_knots=[(0.0, 495), (1.0, 520)],
            f2_knots=[(0.0, 2020), (1.0, 2080)],
            f3_knots=[(0.0, 2880), (1.0, 2920)],
            amp_knots=[
                (0.0, 0.0),
                (0.08, 0.88),
                (0.22, 0.78),
                (0.31, 0.24),
                (0.41, 0.94),
                (0.56, 0.82),
                (0.65, 0.24),
                (0.75, 1.0),
                (0.88, 0.76),
                (1.0, 0.0),
            ],
            breath_knots=[
                (0.0, 0.36),
                (0.24, 0.30),
                (0.31, 0.90),
                (0.39, 0.30),
                (0.58, 0.30),
                (0.65, 0.90),
                (0.74, 0.32),
                (1.0, 0.58),
            ],
            fry_knots=[(0.0, 0.50), (0.35, 0.22), (0.85, 0.52), (1.0, 0.70)],
            inhale_s=0.055,
            exhale_s=0.14,
            vibrato_hz=4.4,
            vibrato_cents=26.0,
            pan_bias=-0.22,
            seed=106,
            sr=sr,
        )

    if kind == "waifu_ara":
        # Ultra-sultry onee-san "Araaa~... araaa~" with languid downward portamento
        return _synth_vocal_utterance(
            0.78,
            f0_knots=[(0.0, 238), (0.20, 274), (0.42, 204), (0.55, 194), (0.74, 256), (1.0, 186)],
            f1_knots=[(0.0, 800), (0.24, 740), (0.46, 490), (0.64, 815), (1.0, 740)],
            f2_knots=[(0.0, 1440), (0.24, 1480), (0.46, 1360), (0.64, 1460), (1.0, 1360)],
            f3_knots=[(0.0, 2760), (1.0, 2680)],
            amp_knots=[
                (0.0, 0.05),
                (0.10, 0.92),
                (0.36, 0.74),
                (0.48, 0.30),
                (0.66, 0.98),
                (0.86, 0.74),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.44), (0.16, 0.32), (0.48, 0.40), (0.84, 0.42), (1.0, 0.64)],
            fry_knots=[(0.0, 0.56), (0.22, 0.16), (0.48, 0.44), (0.84, 0.52), (1.0, 0.78)],
            purr_hz=24.0,
            purr_depth=0.16,
            inhale_s=0.070,
            exhale_s=0.18,
            vibrato_hz=4.1,
            vibrato_cents=36.0,
            pan_bias=0.24,
            seed=108,
            sr=sr,
        )

    if kind == "waifu_mmm":
        # Deep, vibrating, melted "Mmmmmhhh~" purr-hum with vocal fry & warm exhale
        return _synth_vocal_utterance(
            0.70,
            f0_knots=[(0.0, 198), (0.28, 234), (0.62, 220), (0.86, 192), (1.0, 174)],
            f1_knots=[(0.0, 268), (0.50, 286), (1.0, 260)],
            f2_knots=[(0.0, 1140), (0.50, 1210), (1.0, 1080)],
            f3_knots=[(0.0, 2480), (1.0, 2400)],
            amp_knots=[(0.0, 0.04), (0.14, 0.94), (0.68, 0.88), (1.0, 0.0)],
            nasal_knots=[(0.0, 0.94), (0.72, 0.90), (1.0, 0.72)],
            breath_knots=[(0.0, 0.36), (0.22, 0.24), (0.80, 0.40), (1.0, 0.64)],
            fry_knots=[(0.0, 0.66), (0.24, 0.20), (0.78, 0.54), (1.0, 0.80)],
            purr_hz=26.5,
            purr_depth=0.38,
            inhale_s=0.060,
            exhale_s=0.18,
            vibrato_hz=4.0,
            vibrato_cents=32.0,
            pan_bias=-0.16,
            seed=109,
            sr=sr,
        )

    if kind == "waifu_error":
        # Dramatic, breathy, pouting "Aaaah... uuuuh... hhh~" disappointed sigh
        return _synth_vocal_utterance(
            0.74,
            f0_knots=[(0.0, 246), (0.24, 224), (0.45, 192), (0.64, 212), (0.86, 178), (1.0, 162)],
            f1_knots=[(0.0, 580), (0.45, 240), (0.64, 360), (1.0, 320)],
            f2_knots=[(0.0, 1180), (0.45, 580), (0.64, 900), (1.0, 810)],
            f3_knots=[(0.0, 2600), (1.0, 2460)],
            amp_knots=[
                (0.0, 0.0),
                (0.10, 0.90),
                (0.34, 0.82),
                (0.45, 0.34),
                (0.62, 0.94),
                (0.84, 0.70),
                (1.0, 0.0),
            ],
            breath_knots=[(0.0, 0.44), (0.48, 0.34), (1.0, 0.66)],
            fry_knots=[(0.0, 0.52), (0.45, 0.38), (0.84, 0.66), (1.0, 0.82)],
            inhale_s=0.075,
            exhale_s=0.20,
            vibrato_hz=4.8,
            vibrato_cents=34.0,
            pan_bias=0.12,
            seed=107,
            sr=sr,
        )

    # Fallback: classic sensual UwU~
    return _synth_waifu_voice("waifu_uwu", sr=sr)


# ---------------------------------------------------------------------------
# Supporting Late-Night Slow-Jam Rhodes, Smoky Sax, CRT & Tactile ASMR Synths
# ---------------------------------------------------------------------------


def _synth_crt_room_bed(
    n_samples: int,
    *,
    crt_enabled: bool = True,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Velvet midnight room bed: warm CRT hum + lush slow-breathing Eb-maj9 sub-pad."""
    rng = np.random.default_rng(20011025)
    t = np.arange(n_samples, dtype=np.float64) / sr

    fan_l = _fft_bandpass(_pink_noise(n_samples, rng, sr), sr, 100.0, 480.0, order=1.8)
    fan_r = _fft_bandpass(_pink_noise(n_samples, rng, sr), sr, 108.0, 460.0, order=1.8)
    bed = np.zeros((n_samples, 2), dtype=np.float64)
    bed[:, 0] = fan_l * 0.011
    bed[:, 1] = fan_r * 0.011

    # Plush, barely-there candlelit Eb-maj9 slow-jam pad that breathes slowly
    swell = 0.72 + 0.28 * np.sin(2.0 * math.pi * 0.24 * t - 0.6)
    pad_l = (
        0.014 * np.sin(2.0 * math.pi * 77.78 * t)  # Eb2 warm sub
        + 0.008 * np.sin(2.0 * math.pi * 155.56 * t + 0.3)  # Eb3
        + 0.005 * np.sin(2.0 * math.pi * 233.08 * t + 0.9)  # Bb3
        + 0.004 * np.sin(2.0 * math.pi * 293.66 * t + 1.5)  # D4 (maj7)
    ) * swell
    pad_r = (
        0.014 * np.sin(2.0 * math.pi * 77.92 * t + 0.2)
        + 0.008 * np.sin(2.0 * math.pi * 155.90 * t + 0.7)
        + 0.005 * np.sin(2.0 * math.pi * 233.48 * t + 1.1)
        + 0.004 * np.sin(2.0 * math.pi * 349.23 * t + 1.9)  # F4 (maj9)
    ) * swell
    bed[:, 0] += pad_l
    bed[:, 1] += pad_r

    if crt_enabled:
        breath = 1.0 + 0.08 * np.sin(2.0 * math.pi * 0.32 * t)
        hum = (
            0.006 * np.sin(2.0 * math.pi * 50.0 * t)
            + 0.003 * np.sin(2.0 * math.pi * 100.0 * t + 0.4)
        ) * breath
        bed[:, 0] += hum
        bed[:, 1] += hum

    return bed


def _synth_crt_degauss(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Deep, chest-rumbling velvet CRT degauss purr-swell."""
    dur = 0.34
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(1999)

    clunk_n = int(0.024 * sr)
    clunk_t = np.arange(clunk_n, dtype=np.float64) / sr
    clunk_noise = _fft_bandpass(rng.standard_normal(clunk_n), sr, 420.0, 1800.0)
    clunk = (
        clunk_noise * np.exp(-clunk_t / 0.005) * 0.35
        + np.sin(2.0 * math.pi * 240.0 * clunk_t) * np.exp(-clunk_t / 0.009) * 0.55
    )

    atk = np.minimum(1.0, t / 0.016)
    coil_env = atk * np.exp(-t / 0.095)
    freq_drop = 48.0 + 22.0 * np.exp(-t / 0.055)
    phase = 2.0 * math.pi * np.cumsum(freq_drop) / sr
    coil = (
        0.68 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase + 0.3)
        + 0.14 * np.sin(3.0 * phase + 0.9)
    ) * coil_env

    sig = _fft_lowpass(coil, sr, 900.0, order=1.8)
    sig[:clunk_n] += clunk * 0.50
    tail = int(0.032 * sr)
    sig[-tail:] *= np.linspace(1.0, 0.0, tail)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _epiano_note(
    freq_hz: float,
    dur_s: float,
    *,
    sr: int = SAMPLE_RATE,
    brightness: float = 0.45,
    detune_cents: float = 6.2,
    tremolo_hz: float = 3.7,
) -> np.ndarray:
    """Syrupy, chorused, stereo-tremolo 70s/90s Suitcase Rhodes slow-jam note."""
    n = max(64, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr

    det_ratio = 2.0 ** (detune_cents / 1200.0)
    out = np.zeros((n, 2), dtype=np.float64)

    body_env = _env_ad(n, attack_s=0.012, decay_tau_s=dur_s * 0.52, sr=sr)
    fm_env = np.exp(-t / 0.075)
    tine_env = np.exp(-t / 0.032)

    # Classic Suitcase Rhodes stereo autopan tremolo
    trem_l = 0.74 + 0.26 * np.sin(2.0 * math.pi * tremolo_hz * t)
    trem_r = 0.74 + 0.26 * np.sin(2.0 * math.pi * tremolo_hz * t + math.pi)
    trems = (trem_l, trem_r)

    for ch, ratio in enumerate((1.0 / det_ratio, det_ratio)):
        f = freq_hz * ratio
        mod = (brightness * 0.55) * fm_env * np.sin(2.0 * math.pi * (2.0 * f) * t)
        carrier = np.sin(2.0 * math.pi * f * t + mod)
        harm2 = 0.28 * np.sin(2.0 * math.pi * 2.0 * f * t) * np.exp(-t / (dur_s * 0.28))
        harm3 = 0.08 * np.sin(2.0 * math.pi * 3.0 * f * t) * np.exp(-t / (dur_s * 0.16))
        tine = 0.08 * brightness * np.sin(2.0 * math.pi * 7.0 * f * t) * tine_env
        raw = (carrier + harm2 + harm3 + tine) * body_env * trems[ch]
        out[:, ch] = np.tanh(raw * 1.25) / 1.25

    out[:, 0] = _fft_lowpass(out[:, 0], sr, 3400.0, order=1.6)
    out[:, 1] = _fft_lowpass(out[:, 1], sr, 3400.0, order=1.6)
    return out


def _synth_sultry_sax_note(
    freq_hz: float,
    dur_s: float,
    *,
    scoop_semitones: float = -2.2,
    vibrato_hz: float = 4.6,
    vibrato_cents: float = 34.0,
    seed: int = 909,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Smoky late-night tenor saxophone note with sleazy upward pitch scoop & breath."""
    n = max(128, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)

    # Classic 80s/90s slow-jam upward pitch bend scoop into the target note
    scoop_ratio = 2.0 ** (scoop_semitones * np.exp(-t / 0.068) / 12.0)
    vib_depth = (2.0 ** (vibrato_cents / 1200.0) - 1.0) * np.minimum(1.0, (t / 0.14) ** 1.4)
    f_inst = freq_hz * scoop_ratio * (1.0 + vib_depth * np.sin(2.0 * math.pi * vibrato_hz * t))
    ph = 2.0 * math.pi * np.cumsum(f_inst) / sr

    # Warm reed timbre (odd-harmonic saturation + breathy reed air)
    reed = np.tanh(1.85 * np.sin(ph) + 0.55 * np.sin(2.0 * ph + 0.2) + 0.35 * np.sin(3.0 * ph))
    air = _fft_bandpass(_pink_noise(n, rng, sr), sr, 1100.0, 4200.0, order=1.5) * 0.22
    env = np.minimum(1.0, t / 0.055) * np.exp(-np.maximum(0.0, t - 0.055) / max(0.12, dur_s * 0.58))
    tail = min(n // 4, int(0.040 * sr))
    if tail > 1:
        env[-tail:] *= np.linspace(1.0, 0.0, tail)

    sig = (reed + air) * env
    sig = _fft_lowpass(sig, sr, 2400.0, order=1.8)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_xp_startup_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Drippingly sensual neo-soul Eb-maj9#11 Suitcase Rhodes roll + smoky sax lick."""
    dur = 1.25
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    # Slow, syrupy rolled neo-soul Eb-maj9#11 chord
    notes = (
        (0.000, 155.56, 0.92, 0.32, 0.36),  # Eb3 velvet bass
        (0.055, 311.13, 0.88, 0.45, 0.52),  # Eb4
        (0.115, 392.00, 0.86, 0.48, 0.50),  # G4
        (0.175, 466.16, 0.86, 0.52, 0.54),  # Bb4
        (0.240, 587.33, 0.86, 0.56, 0.54),  # D5 (maj7)
        (0.310, 698.46, 0.84, 0.58, 0.52),  # F5 (maj9)
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=6.5)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)

    # Smoky late-night sax pitch-bend lick melting over the chord
    sax1 = _synth_sultry_sax_note(466.16, 0.34, scoop_semitones=-2.5, seed=911, sr=sr)  # Bb4
    sax2 = _synth_sultry_sax_note(523.25, 0.52, scoop_semitones=-1.8, seed=912, sr=sr)  # C5 -> swoon
    _mix_into(buf, 0.22, sax1, gain=0.42, pan=-0.28, sr=sr)
    _mix_into(buf, 0.48, sax2, gain=0.46, pan=0.22, sr=sr)

    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_xp_error_chord(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Smoky noir Fm9 Suitcase Rhodes chord with a slow, moody pitch-sag."""
    dur = 0.56
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    env = _env_ad(n, attack_s=0.012, decay_tau_s=0.18, sr=sr)

    # Dramatic pitch sag (like a melting cassette tape in a dim room)
    sag = 1.0 - 0.022 * (1.0 - np.exp(-t / 0.14))
    freqs = (174.61, 207.65, 261.63, 311.13, 392.00)  # Fm9
    amps = (0.44, 0.36, 0.34, 0.32, 0.26)
    mono = np.zeros(n, dtype=np.float64)
    for f, a in zip(freqs, amps):
        ph = 2.0 * math.pi * np.cumsum(f * sag) / sr
        mono += a * (
            np.sin(ph)
            + 0.35 * np.sin(2.0 * ph) * np.exp(-t / 0.12)
            + 0.14 * np.sin(3.0 * ph) * np.exp(-t / 0.06)
        )
    mono = _fft_lowpass(np.tanh(mono * env * 1.3), sr, 1800.0, order=1.8)
    trem_l = 0.78 + 0.22 * np.sin(2.0 * math.pi * 4.2 * t)
    trem_r = 0.78 + 0.22 * np.sin(2.0 * math.pi * 4.2 * t + math.pi)
    stereo = np.column_stack((mono * trem_l, np.roll(mono, 18) * trem_r))
    peak = float(np.max(np.abs(stereo)))
    return stereo / peak if peak > 1e-9 else stereo


def _synth_xp_nav_click(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Silky late-night finger-snap / soft intimate tongue-click."""
    dur = 0.042
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(2001)

    body = (
        0.70 * np.sin(2.0 * math.pi * 1180.0 * t) * np.exp(-t / 0.0055)
        + 0.42 * np.sin(2.0 * math.pi * 2240.0 * t) * np.exp(-t / 0.0032)
        + 0.30 * np.sin(2.0 * math.pi * 620.0 * t) * np.exp(-t / 0.0070)
    )
    snap = _fft_bandpass(rng.standard_normal(n), sr, 1400.0, 4200.0) * np.exp(-t / 0.0028)
    sig = body + snap * 0.32
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_xp_balloon_pop(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Juicy, resonant ASMR lip-smack / kiss-pop."""
    dur = 0.095
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(2002)

    f_inst = 320.0 + 780.0 * (1.0 - np.exp(-t / 0.014))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
    env = _env_ad(n, attack_s=0.003, decay_tau_s=0.024, sr=sr)
    kiss = (np.sin(phase) + 0.24 * np.sin(2.0 * phase)) * env
    air = _fft_bandpass(_pink_noise(n, rng, sr), sr, 1600.0, 4800.0) * np.exp(-t / 0.018) * 0.22
    sig = kiss + air
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_xp_tada_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Melting R&B slow-jam cadence (Bb13 -> Eb-maj9) + sultry tenor sax sigh."""
    dur = 0.96
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    notes = (
        (0.000, 233.08, 0.56, 0.42, 0.44),  # Bb3
        (0.055, 415.30, 0.56, 0.48, 0.46),  # Ab4 (7th)
        (0.110, 587.33, 0.58, 0.54, 0.48),  # D5 (3rd)
        (0.190, 311.13, 0.72, 0.52, 0.56),  # Eb4 resolution
        (0.250, 622.25, 0.70, 0.58, 0.54),  # Eb5
        (0.315, 698.46, 0.68, 0.62, 0.56),  # F5 (maj9)
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=6.8)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)

    sax = _synth_sultry_sax_note(783.99, 0.58, scoop_semitones=-3.0, seed=913, sr=sr)  # G5 swoon
    _mix_into(buf, 0.24, sax, gain=0.45, pan=0.26, sr=sr)

    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_mouse_click(*, press: bool = True, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Warm, velvet-damped tactile ASMR click (soft low-mid body, no harshness)."""
    dur = 0.026 if press else 0.020
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(4201 if press else 4202)

    if press:
        snap = _fft_bandpass(rng.standard_normal(n), sr, 1500.0, 4600.0) * np.exp(-t / 0.0022)
        shell = (
            0.65 * np.sin(2.0 * math.pi * 880.0 * t) * np.exp(-t / 0.0046)
            + 0.38 * np.sin(2.0 * math.pi * 1850.0 * t) * np.exp(-t / 0.0028)
        )
        sig = snap * 0.52 + shell * 0.65
    else:
        snap = _fft_bandpass(rng.standard_normal(n), sr, 2100.0, 5600.0) * np.exp(-t / 0.0018)
        shell = 0.52 * np.sin(2.0 * math.pi * 2350.0 * t) * np.exp(-t / 0.0026)
        sig = snap * 0.45 + shell * 0.50

    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_mouse_pad_swish(
    duration_s: float,
    *,
    seed: int = 101,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Silky satin-sheets glide / slow intimate ASMR brush across the stereo field."""
    dur = max(0.08, min(1.5, duration_s))
    n = int(dur * sr)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    speed_env = np.sin(math.pi * t) ** 1.35
    silk = _fft_bandpass(_pink_noise(n, rng, sr), sr, 380.0, 2400.0, order=1.6)
    shimmer = 0.88 + 0.12 * np.sin(2.0 * math.pi * 14.0 * (t * dur))
    sig = silk * speed_env * shimmer
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_scroll_tick(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Soft, velvety ASMR fingernail tap / warm tactile ratchet tick."""
    dur = 0.020
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(707)
    p = max(0.75, min(1.35, float(pitch)))

    tick = (
        0.65 * np.sin(2.0 * math.pi * (1280.0 * p) * t) * np.exp(-t / 0.0032)
        + 0.40 * np.sin(2.0 * math.pi * (680.0 * p) * t) * np.exp(-t / 0.0044)
    )
    grit = _fft_bandpass(rng.standard_normal(n), sr, 1300.0 * p, 3600.0 * p) * np.exp(-t / 0.0022)
    sig = tick + grit * 0.26
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_hdd_seek_burst(
    duration_s: float = 0.24,
    *,
    seed: int = 808,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm, muted, purring IDE hard-drive seek chatter."""
    dur = max(0.10, min(0.65, duration_s))
    n = int(dur * sr)
    buf = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    t_cur = 0.006
    while t_cur < dur - 0.025:
        c_len = int(0.018 * sr)
        tc = np.arange(c_len, dtype=np.float64) / sr
        f_body = float(rng.uniform(340.0, 560.0))
        f_tap = float(rng.uniform(1050.0, 1750.0))
        tap = (
            0.60 * np.sin(2.0 * math.pi * f_body * tc) * np.exp(-tc / 0.0038)
            + 0.30 * np.sin(2.0 * math.pi * f_tap * tc) * np.exp(-tc / 0.0020)
            + 0.25 * _fft_bandpass(rng.standard_normal(c_len), sr, 420.0, 1900.0) * np.exp(-tc / 0.0026)
        )
        amp = float(rng.uniform(0.55, 1.0))
        idx = int(t_cur * sr)
        end = min(n, idx + c_len)
        buf[idx:end] += tap[: end - idx] * amp
        t_cur += float(rng.uniform(0.028, 0.070))

    buf = _fft_lowpass(buf, sr, 2000.0, order=1.8)
    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


# ---------------------------------------------------------------------------
# Storyboard -> SoundEvent Timeline Extraction (Waifu Sensual ASMR Hero Mix!)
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
    """Extract frame-accurate cues with the anime waifu's sensual ASMR vocals as main & loudest."""
    events: list[SoundEvent] = []
    if not keyframes or not frame_starts_s:
        return events

    # Subtle background CRT power-on + IDE drive seek
    if crt_enabled:
        events.append(SoundEvent(time_s=0.0, kind="crt_degauss", pan=0.0, gain=0.14))
    events.append(SoundEvent(time_s=0.04, kind="hdd_seek", pan=-0.22, gain=0.07, duration_s=0.22))

    # Supporting slow-jam XP chime + HERO opening waifu vocalization!
    last_waifu_t = -1.0
    if is_error:
        events.append(SoundEvent(time_s=0.10, kind="xp_error", pan=0.0, gain=0.28))
        if waifu_enabled:
            events.append(SoundEvent(time_s=0.26, kind="waifu_error", pan=0.14, gain=1.00))
            last_waifu_t = 0.26
    else:
        events.append(SoundEvent(time_s=0.05, kind="xp_startup", pan=0.0, gain=0.26))
        if waifu_enabled:
            # Iconic opening smoky "UwU~" right as the desktop wakes up!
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

        # --- Cursor glide swish (silky satin-sheets brush) ---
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
                swish_gain = min(0.06, 0.030 + glide_dist / 8500.0)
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
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.20))
            events.append(SoundEvent(time_s=t + 0.015, kind="xp_nav_click", pan=pan_cur, gain=0.18))

        if getattr(kf, "selected_icon_id", None) and (
            prev is None or getattr(prev, "selected_icon_id", None) != getattr(kf, "selected_icon_id", None)
        ):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.20))
            events.append(SoundEvent(time_s=t + 0.055, kind="mouse_up", pan=pan_cur, gain=0.14))
            events.append(SoundEvent(time_s=t + 0.11, kind="mouse_down", pan=pan_cur, gain=0.22))
            events.append(SoundEvent(time_s=t + 0.125, kind="xp_nav_click", pan=pan_cur, gain=0.20))
            events.append(SoundEvent(time_s=t + 0.14, kind="hdd_seek", pan=-0.20, gain=0.08, duration_s=0.18))

        # --- Soft waifu footstep taps while walking across the desktop ---
        cur_wx = getattr(kf, "waifu_x", None)
        prev_wx = getattr(prev, "waifu_x", None) if prev is not None else None
        if cur_wx is not None and prev_wx is not None and abs(cur_wx - prev_wx) >= 14:
            if (t - last_step_t) >= 0.16:
                w_pan = _screen_x_to_pan((cur_wx, 0), screen_w)
                events.append(SoundEvent(time_s=t, kind="scroll_tick", pan=w_pan, gain=0.055, pitch=1.35))
                last_step_t = t

        # --- Picture & Fax Viewer click + sensual anime reaction ---
        if kf.gallery_pressed and (prev is None or prev.gallery_pressed != kf.gallery_pressed):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.20))
            events.append(SoundEvent(time_s=t + 0.012, kind="xp_nav_click", pan=pan_cur, gain=0.18))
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
                    gain=0.075,
                    duration_s=0.15,
                )
            )
            # Present the newly revealed photo with "OwO~?" or "Nyaa~"
            if kf.waifu_pose == "point":
                present_kind = "waifu_owo" if (kf.photo_index % 2 == 1) else "waifu_nyaa"
                if _emit_waifu(t + 0.42, present_kind, gain=0.96, min_gap=0.40):
                    emitted_waifu = True

        # --- Luna vertical scrollbar grab, drag ratchets, and sultry chuckles/purrs ---
        if kf.scrollbar_pressed and (prev is None or not prev.scrollbar_pressed):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.18))
            last_scroll_tick_t = t - 0.04
            scroll_kind = ("waifu_ehehe", "waifu_mmm", "waifu_nyaa")[scroll_voice_idx % 3]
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
                        gain=0.09,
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
                        gain=0.06,
                        duration_s=0.14,
                    )
                )
                last_hdd_scroll_t = t

        if not kf.scrollbar_pressed and prev is not None and prev.scrollbar_pressed:
            events.append(SoundEvent(time_s=t, kind="mouse_up", pan=pan_cur, gain=0.13))

        # --- Waifu finale celebration ("Kyaa~... UwU~...") ---
        if prev is not None and kf.waifu_pose == "happy" and prev.waifu_pose != "happy":
            events.append(SoundEvent(time_s=t, kind="xp_tada", pan=0.0, gain=0.26))
            if _emit_waifu(t + 0.04, "waifu_kyaa", gain=1.00, min_gap=0.30):
                emitted_waifu = True
                # Follow up with a melting signature "UwU~" if timeline allows
                if t + 0.56 < total_duration_s - 0.25:
                    _emit_waifu(t + 0.52, "waifu_uwu", gain=1.00, min_gap=0.40)

        # --- Waifu presenting ("Ara~!" / "Mmh~" / "OwO~?" / "Nyaa~") ---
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

        # --- Second shy "OwO~?" reaction on error card when she says "Kokeile uudestaan!" ---
        if (
            is_error
            and prev is not None
            and kf.waifu_speech
            and kf.waifu_speech != prev.waifu_speech
        ):
            if _emit_waifu(t + 0.04, "waifu_owo", gain=0.94, min_gap=0.55):
                emitted_waifu = True

        # --- Juicy kiss-pop balloon cue when she isn't speaking right there ---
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
            events.append(SoundEvent(time_s=t, kind="xp_balloon_pop", pan=0.22, gain=0.09))
            last_balloon_t = t

        if i == n - 1 and glide_start_t is not None and glide_dist >= 18.0:
            events.append(
                SoundEvent(
                    time_s=glide_start_t,
                    kind="mouse_glide",
                    pan=0.26 if waifu_enabled else pan_cur,
                    gain=min(0.06, 0.030 + glide_dist / 8500.0),
                    duration_s=max(0.08, next_t - glide_start_t),
                )
            )

    events.sort(key=lambda e: e.time_s)
    return events


# ---------------------------------------------------------------------------
# Full Soundtrack Mixer (Waifu ASMR Hero Bus + Velvet Ducking + WAV Encoder)
# ---------------------------------------------------------------------------


def _smooth_envelope(mono: np.ndarray, window_ms: float = 36.0, sr: int = SAMPLE_RATE) -> np.ndarray:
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
    """Synthesize a mastered stereo float64 soundtrack with sensual ASMR waifu vocals as main & loudest."""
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

    # 3-bus architecture: Velvet CRT/Slow-Jam bed, Neo-Soul XP chimes, and HERO Binaural Waifu vocals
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

    bg_mix = hw_bus + _apply_stereo_room(xp_bus, sr=sr, wet=0.26)

    if waifu_enabled and float(np.max(np.abs(waifu_bus))) > 1e-6:
        # Deep, silky sidechain ducking so the slow-jam bed melts around her close-mic whispers
        waifu_env = _smooth_envelope(0.5 * (waifu_bus[:, 0] + waifu_bus[:, 1]), window_ms=42.0, sr=sr)
        duck = (1.0 - 0.58 * np.minimum(1.0, waifu_env * 2.4))[:, None]
        waifu_polished = _apply_stereo_room(waifu_bus, sr=sr, wet=0.18)
        mix = bg_mix * duck + waifu_polished
    else:
        mix = bg_mix

    # Warm analog tube soft-limiter + lush -1.0 dBFS master leveling
    mix = np.tanh(mix * 1.25) / 1.25
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    target_peak = 0.89 if waifu_enabled else 0.78
    if peak > 1e-6:
        scale = min(2.3, target_peak / peak)
        mix = mix * scale

    fade_in = min(n_samples // 4, int(0.016 * sr))
    fade_out = min(n_samples // 3, int(0.110 * sr))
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
