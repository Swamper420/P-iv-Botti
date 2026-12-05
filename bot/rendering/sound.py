"""Procedural + pre-generated neural voice audio engine for 4:3 Windows XP CRT desktop videos.

Generates a synchronized 44.1 kHz stereo WAV soundtrack:
- Hero-level pre-generated neural Japanese anime waifu voice lines loaded cleanly from
  ``bot/rendering/assets/waifu_voices/*.wav`` (with zero-dependency fallback) mixed
  front-and-center with smooth sidechain ducking and zero distortion
- Supporting lush, clean slow-jam Suitcase Rhodes Windows XP chimes (startup, tada,
  error chord, soft nav click, gentle pop)
- Subtle, clean vintage CRT room bed, warm degauss thump, silky mouse glides,
  and soft tactile clicks & HDD seeks
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
from typing import Any, Sequence
import wave

import numpy as np

SAMPLE_RATE = 44100
WAIFU_VOICES_DIR = Path(__file__).resolve().parent / "assets" / "waifu_voices"
_VOICE_ASSET_CACHE: dict[tuple[str, int], np.ndarray] = {}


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
# Fast, clean frequency-domain DSP helpers (pure NumPy, zero distortion)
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
        bus[start : start + n] += chunk * gain
    else:
        p = max(-1.0, min(1.0, float(pan)))
        angle = (p + 1.0) * (math.pi * 0.25)
        l_gain = math.cos(angle) * gain
        r_gain = math.sin(angle) * gain
        bus[start : start + n, 0] += chunk * l_gain
        bus[start : start + n, 1] += chunk * r_gain


def _apply_stereo_room(bus: np.ndarray, sr: int = SAMPLE_RATE, wet: float = 0.14) -> np.ndarray:
    """Add clean, warm stereo room ambience without phasing or distortion."""
    if bus.shape[0] < 64 or wet <= 0.0:
        return bus
    taps = (
        (29.0, 0.30, 0.22, True),
        (47.0, 0.20, 0.28, False),
        (73.0, 0.16, 0.12, True),
        (109.0, 0.11, 0.14, False),
        (157.0, 0.07, 0.06, True),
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
    rev[:, 0] = _fft_lowpass(rev[:, 0], sr, 3200.0, order=1.5)
    rev[:, 1] = _fft_lowpass(rev[:, 1], sr, 3100.0, order=1.5)
    return bus + rev * wet


# ---------------------------------------------------------------------------
# Hero Pre-Generated Neural Waifu Voice Lines (with Clean Fallback)
# ---------------------------------------------------------------------------


def _load_waifu_voice_wav(kind: str, sr: int = SAMPLE_RATE) -> np.ndarray | None:
    """Load a pre-generated 16-bit PCM WAV voice line from assets/waifu_voices/."""
    cache_key = (kind, sr)
    cached = _VOICE_ASSET_CACHE.get(cache_key)
    if cached is not None:
        return cached

    wav_path = WAIFU_VOICES_DIR / f"{kind}.wav"
    if not wav_path.is_file():
        return None

    with wave.open(str(wav_path), "rb") as wf:
        file_sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2 or n_frames == 0:
        return None

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    if file_sr != sr and len(samples) > 1:
        new_len = max(1, int(round(len(samples) * sr / float(file_sr))))
        x_old = np.linspace(0.0, 1.0, len(samples), dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        samples = np.interp(x_new, x_old, samples)

    # Clean peak normalization with gentle de-click fades (zero saturation/distortion)
    peak = float(np.max(np.abs(samples)))
    if peak > 1e-6:
        samples = samples * (0.94 / peak)

    fi = min(len(samples) // 8, int(0.008 * sr))
    fo = min(len(samples) // 6, int(0.018 * sr))
    if fi > 1:
        samples[:fi] *= np.linspace(0.0, 1.0, fi)
    if fo > 1:
        samples[-fo:] *= np.linspace(1.0, 0.0, fo)

    _VOICE_ASSET_CACHE[cache_key] = samples
    return samples


def _synth_waifu_fallback(kind: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Clean, gentle sine-chime fallback if a voice WAV asset is missing."""
    dur = 0.42
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f_start, f_end = (330.0, 260.0) if kind == "waifu_error" else (392.0, 523.25)
    f = f_start + (f_end - f_start) * (t / dur)
    ph = 2.0 * math.pi * np.cumsum(f) / sr
    env = _env_ad(n, attack_s=0.02, decay_tau_s=0.16, sr=sr)
    return (0.75 * np.sin(ph) + 0.20 * np.sin(2.0 * ph)) * env


def _synth_waifu_voice(kind: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Return a clean, pre-generated neural anime waifu voice line (fallback if absent)."""
    loaded = _load_waifu_voice_wav(kind, sr=sr)
    if loaded is not None:
        return loaded
    if kind != "waifu_uwu":
        fallback_uwu = _load_waifu_voice_wav("waifu_uwu", sr=sr)
        if fallback_uwu is not None:
            return fallback_uwu
    return _synth_waifu_fallback(kind, sr=sr)


# ---------------------------------------------------------------------------
# Supporting Clean Slow-Jam Suitcase Rhodes, CRT & Tactile Hardware Synths
# ---------------------------------------------------------------------------


def _synth_crt_room_bed(
    n_samples: int,
    *,
    crt_enabled: bool = True,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Subtle, clean midnight room bed: soft CRT hum + barely-there warm Eb-maj9 pad."""
    rng = np.random.default_rng(20011025)
    t = np.arange(n_samples, dtype=np.float64) / sr

    fan_l = _fft_bandpass(_pink_noise(n_samples, rng, sr), sr, 120.0, 520.0, order=1.8)
    fan_r = _fft_bandpass(_pink_noise(n_samples, rng, sr), sr, 128.0, 500.0, order=1.8)
    bed = np.zeros((n_samples, 2), dtype=np.float64)
    bed[:, 0] = fan_l * 0.008
    bed[:, 1] = fan_r * 0.008

    # Ultra-clean, quiet slow-breathing Eb-maj9 velvet pad
    swell = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.25 * t - 0.5)
    pad_l = (
        0.009 * np.sin(2.0 * math.pi * 155.56 * t)  # Eb3
        + 0.006 * np.sin(2.0 * math.pi * 233.08 * t + 0.7)  # Bb3
        + 0.004 * np.sin(2.0 * math.pi * 293.66 * t + 1.3)  # D4
    ) * swell
    pad_r = (
        0.009 * np.sin(2.0 * math.pi * 155.78 * t + 0.3)
        + 0.006 * np.sin(2.0 * math.pi * 233.36 * t + 1.0)
        + 0.004 * np.sin(2.0 * math.pi * 349.23 * t + 1.7)  # F4
    ) * swell
    bed[:, 0] += pad_l
    bed[:, 1] += pad_r

    if crt_enabled:
        hum = 0.004 * np.sin(2.0 * math.pi * 50.0 * t) + 0.002 * np.sin(2.0 * math.pi * 100.0 * t)
        bed[:, 0] += hum
        bed[:, 1] += hum

    return bed


def _synth_crt_degauss(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Clean, warm vintage CRT power-on degauss thump."""
    dur = 0.28
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(1999)

    clunk_n = int(0.020 * sr)
    clunk_t = np.arange(clunk_n, dtype=np.float64) / sr
    clunk_noise = _fft_bandpass(rng.standard_normal(clunk_n), sr, 500.0, 2200.0)
    clunk = (
        clunk_noise * np.exp(-clunk_t / 0.004) * 0.35
        + np.sin(2.0 * math.pi * 280.0 * clunk_t) * np.exp(-clunk_t / 0.007) * 0.50
    )

    atk = np.minimum(1.0, t / 0.012)
    coil_env = atk * np.exp(-t / 0.075)
    freq_drop = 50.0 + 18.0 * np.exp(-t / 0.045)
    phase = 2.0 * math.pi * np.cumsum(freq_drop) / sr
    coil = (0.68 * np.sin(phase) + 0.26 * np.sin(2.0 * phase + 0.3)) * coil_env

    sig = _fft_lowpass(coil, sr, 900.0, order=1.8)
    sig[:clunk_n] += clunk * 0.45
    tail = int(0.024 * sr)
    sig[-tail:] *= np.linspace(1.0, 0.0, tail)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _epiano_note(
    freq_hz: float,
    dur_s: float,
    *,
    sr: int = SAMPLE_RATE,
    brightness: float = 0.42,
    detune_cents: float = 4.5,
    tremolo_hz: float = 3.6,
) -> np.ndarray:
    """Clean, silky, stereo-tremolo Suitcase Rhodes electric-piano note (zero distortion)."""
    n = max(64, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr

    det_ratio = 2.0 ** (detune_cents / 1200.0)
    out = np.zeros((n, 2), dtype=np.float64)

    body_env = _env_ad(n, attack_s=0.010, decay_tau_s=dur_s * 0.48, sr=sr)
    fm_env = np.exp(-t / 0.070)
    tine_env = np.exp(-t / 0.030)

    trem_l = 0.80 + 0.20 * np.sin(2.0 * math.pi * tremolo_hz * t)
    trem_r = 0.80 + 0.20 * np.sin(2.0 * math.pi * tremolo_hz * t + math.pi)
    trems = (trem_l, trem_r)

    for ch, ratio in enumerate((1.0 / det_ratio, det_ratio)):
        f = freq_hz * ratio
        mod = (brightness * 0.48) * fm_env * np.sin(2.0 * math.pi * (2.0 * f) * t)
        carrier = np.sin(2.0 * math.pi * f * t + mod)
        harm2 = 0.22 * np.sin(2.0 * math.pi * 2.0 * f * t) * np.exp(-t / (dur_s * 0.26))
        harm3 = 0.06 * np.sin(2.0 * math.pi * 3.0 * f * t) * np.exp(-t / (dur_s * 0.14))
        tine = 0.07 * brightness * np.sin(2.0 * math.pi * 7.0 * f * t) * tine_env
        out[:, ch] = (carrier + harm2 + harm3 + tine) * body_env * trems[ch]

    out[:, 0] = _fft_lowpass(out[:, 0], sr, 3600.0, order=1.5)
    out[:, 1] = _fft_lowpass(out[:, 1], sr, 3600.0, order=1.5)
    return out


def _synth_xp_startup_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Lush, silky slow-rolled neo-soul Eb-maj9 Suitcase Rhodes chime."""
    dur = 1.15
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    notes = (
        (0.000, 155.56, 0.88, 0.28, 0.34),  # Eb3
        (0.055, 311.13, 0.84, 0.40, 0.50),  # Eb4
        (0.115, 392.00, 0.82, 0.44, 0.48),  # G4
        (0.175, 466.16, 0.82, 0.48, 0.52),  # Bb4
        (0.240, 587.33, 0.80, 0.52, 0.52),  # D5 (maj7)
        (0.310, 698.46, 0.78, 0.54, 0.50),  # F5 (maj9)
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=4.8)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)

    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_xp_error_chord(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Clean, moody noir Fm9 Suitcase Rhodes chord."""
    dur = 0.50
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    notes = (
        (0.000, 174.61, 0.46, 0.30, 0.44),  # F3
        (0.018, 207.65, 0.44, 0.32, 0.36),  # Ab3
        (0.036, 261.63, 0.42, 0.35, 0.36),  # C4
        (0.054, 311.13, 0.42, 0.38, 0.34),  # Eb4
        (0.072, 392.00, 0.40, 0.40, 0.30),  # G4 (9th)
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=4.0)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)

    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_xp_nav_click(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Soft, clean woody XP navigation click."""
    dur = 0.034
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(2001)

    body = (
        0.65 * np.sin(2.0 * math.pi * 1240.0 * t) * np.exp(-t / 0.0048)
        + 0.38 * np.sin(2.0 * math.pi * 2380.0 * t) * np.exp(-t / 0.0028)
        + 0.25 * np.sin(2.0 * math.pi * 640.0 * t) * np.exp(-t / 0.0058)
    )
    snap = _fft_bandpass(rng.standard_normal(n), sr, 1500.0, 4400.0) * np.exp(-t / 0.0022)
    sig = body + snap * 0.28
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_xp_balloon_pop(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Clean, bubbly, soft notification pop."""
    dur = 0.085
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr

    f_inst = 360.0 + 580.0 * (1.0 - np.exp(-t / 0.016))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
    env = _env_ad(n, attack_s=0.003, decay_tau_s=0.022, sr=sr)
    bubble = (np.sin(phase) + 0.16 * np.sin(2.0 * phase)) * env
    peak = float(np.max(np.abs(bubble)))
    return bubble / peak if peak > 1e-9 else bubble


def _synth_xp_tada_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Clean, lush slow-jam Rhodes resolution cadence (Bb13 -> Eb-maj9)."""
    dur = 0.88
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    notes = (
        (0.000, 233.08, 0.52, 0.38, 0.42),  # Bb3
        (0.055, 415.30, 0.52, 0.44, 0.44),  # Ab4
        (0.110, 587.33, 0.54, 0.48, 0.46),  # D5
        (0.185, 311.13, 0.66, 0.48, 0.52),  # Eb4
        (0.245, 622.25, 0.64, 0.54, 0.50),  # Eb5
        (0.310, 698.46, 0.62, 0.58, 0.52),  # F5 (maj9)
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=5.0)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)

    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_mouse_click(*, press: bool = True, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Clean, soft tactile mouse click."""
    dur = 0.024 if press else 0.018
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(4201 if press else 4202)

    if press:
        snap = _fft_bandpass(rng.standard_normal(n), sr, 1800.0, 5200.0) * np.exp(-t / 0.0020)
        shell = (
            0.60 * np.sin(2.0 * math.pi * 960.0 * t) * np.exp(-t / 0.0040)
            + 0.38 * np.sin(2.0 * math.pi * 2100.0 * t) * np.exp(-t / 0.0025)
        )
        sig = snap * 0.55 + shell * 0.60
    else:
        snap = _fft_bandpass(rng.standard_normal(n), sr, 2400.0, 6200.0) * np.exp(-t / 0.0016)
        shell = 0.48 * np.sin(2.0 * math.pi * 2600.0 * t) * np.exp(-t / 0.0022)
        sig = snap * 0.48 + shell * 0.48

    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_mouse_pad_swish(
    duration_s: float,
    *,
    seed: int = 101,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Soft, silky cloth mouse-pad glide."""
    dur = max(0.08, min(1.5, duration_s))
    n = int(dur * sr)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    speed_env = np.sin(math.pi * t) ** 1.4
    silk = _fft_bandpass(_pink_noise(n, rng, sr), sr, 420.0, 2000.0, order=1.6)
    sig = silk * speed_env
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_scroll_tick(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Clean, subtle tactile scroll-wheel tick."""
    dur = 0.018
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(707)
    p = max(0.75, min(1.35, float(pitch)))

    tick = (
        0.60 * np.sin(2.0 * math.pi * (1420.0 * p) * t) * np.exp(-t / 0.0028)
        + 0.36 * np.sin(2.0 * math.pi * (760.0 * p) * t) * np.exp(-t / 0.0038)
    )
    grit = _fft_bandpass(rng.standard_normal(n), sr, 1500.0 * p, 4000.0 * p) * np.exp(-t / 0.0020)
    sig = tick + grit * 0.25
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_hdd_seek_burst(
    duration_s: float = 0.24,
    *,
    seed: int = 808,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Clean, warm 2000s IDE hard-drive seek chatter."""
    dur = max(0.10, min(0.65, duration_s))
    n = int(dur * sr)
    buf = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    t_cur = 0.006
    while t_cur < dur - 0.025:
        c_len = int(0.016 * sr)
        tc = np.arange(c_len, dtype=np.float64) / sr
        f_body = float(rng.uniform(380.0, 620.0))
        f_tap = float(rng.uniform(1150.0, 1850.0))
        tap = (
            0.55 * np.sin(2.0 * math.pi * f_body * tc) * np.exp(-tc / 0.0034)
            + 0.30 * np.sin(2.0 * math.pi * f_tap * tc) * np.exp(-tc / 0.0018)
            + 0.25 * _fft_bandpass(rng.standard_normal(c_len), sr, 460.0, 2100.0) * np.exp(-tc / 0.0022)
        )
        amp = float(rng.uniform(0.55, 1.0))
        idx = int(t_cur * sr)
        end = min(n, idx + c_len)
        buf[idx:end] += tap[: end - idx] * amp
        t_cur += float(rng.uniform(0.028, 0.068))

    buf = _fft_lowpass(buf, sr, 2200.0, order=1.8)
    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_footstep(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Soft, cushioned sneaker footstep on the desktop floor (distinct from scroll ticks)."""
    dur = 0.055
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    p = max(0.75, min(1.30, float(pitch)))
    rng = np.random.default_rng(int(round(p * 1000)) + 31)

    # Cushioned rubber sole thump with fast downward pitch drop
    f_sole = (145.0 * p) * np.exp(-t / 0.011) + 64.0 * p
    ph = 2.0 * math.pi * np.cumsum(f_sole) / sr
    sole = np.sin(ph) * _env_ad(n, attack_s=0.002, decay_tau_s=0.010, sr=sr)
    # Soft upper-tap + tiny sneaker scuff
    tap = 0.34 * np.sin(2.0 * math.pi * (410.0 * p) * t) * np.exp(-t / 0.0055)
    scuff = _fft_bandpass(rng.standard_normal(n), sr, 1400.0 * p, 3800.0 * p) * np.exp(-t / 0.0048)
    sig = _fft_lowpass(sole * 0.78 + tap + scuff * 0.22, sr, 3400.0, order=1.6)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_window_open(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Airy Windows XP wireframe zoom-open swoosh + crisp crystalline glass interval."""
    dur = 0.24
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(2005)

    # Smooth upward swoosh following the zooming wireframe rectangle
    f_sw = 260.0 + 780.0 * (1.0 - np.exp(-t / 0.065))
    ph_sw = 2.0 * math.pi * np.cumsum(f_sw) / sr
    sw_env = np.sin(math.pi * np.minimum(1.0, t / 0.17)) ** 1.3 * (t <= 0.17)
    air = _fft_bandpass(_pink_noise(n, rng, sr), sr, 500.0, 2800.0, order=1.6) * sw_env
    swoosh = (0.42 * np.sin(ph_sw) * sw_env + 0.35 * air)

    # Bright, delicate glass chime landing right as the window snaps open
    buf = np.zeros((n, 2), dtype=np.float64)
    buf[:, 0] = swoosh
    buf[:, 1] = swoosh
    n1 = _epiano_note(466.16, 0.18, sr=sr, brightness=0.55, detune_cents=3.5)  # Bb4
    n2 = _epiano_note(622.25, 0.18, sr=sr, brightness=0.62, detune_cents=4.0)  # Eb5
    _mix_into(buf, 0.035, n1, gain=0.45, sr=sr)
    _mix_into(buf, 0.085, n2, gain=0.55, sr=sr)
    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_window_close(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Soft descending XP window-dismiss pop & airy vanish."""
    dur = 0.18
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(2006)

    f_drop = 540.0 * np.exp(-t / 0.055) + 185.0
    ph = 2.0 * math.pi * np.cumsum(f_drop) / sr
    env = _env_ad(n, attack_s=0.004, decay_tau_s=0.042, sr=sr)
    air = _fft_bandpass(_pink_noise(n, rng, sr), sr, 360.0, 1900.0, order=1.6) * np.exp(-t / 0.045)
    sig = (0.72 * np.sin(ph) + 0.18 * np.sin(2.0 * ph)) * env + air * 0.25
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_taskbar_click(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Crisp tactile XP taskbar tab switch click + gentle focus blip."""
    dur = 0.062
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(2007)

    click = _fft_bandpass(rng.standard_normal(n), sr, 1400.0, 4600.0) * np.exp(-t / 0.0025)
    f_chirp = 680.0 + 340.0 * (1.0 - np.exp(-t / 0.015))
    ph = 2.0 * math.pi * np.cumsum(f_chirp) / sr
    blip = np.sin(ph) * _env_ad(n, attack_s=0.002, decay_tau_s=0.016, sr=sr)
    sig = click * 0.45 + blip * 0.72
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_cursor_hover(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Ultra-soft tactile UI hover micro-tick."""
    dur = 0.016
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.sin(2.0 * math.pi * 1880.0 * t) * _env_ad(n, attack_s=0.001, decay_tau_s=0.0038, sr=sr)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_acro_jump(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Lively springy upward takeoff whoosh for hops and acrobatic launches."""
    dur = 0.16
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    p = max(0.75, min(1.35, float(pitch)))
    rng = np.random.default_rng(int(round(p * 1000)) + 88)

    f_rise = (210.0 * p) + (380.0 * p) * (1.0 - np.exp(-t / 0.055))
    ph = 2.0 * math.pi * np.cumsum(f_rise) / sr
    env = _env_ad(n, attack_s=0.008, decay_tau_s=0.046, sr=sr)
    air = _fft_bandpass(_pink_noise(n, rng, sr), sr, 600.0, 2900.0, order=1.6) * env
    sig = (0.72 * np.sin(ph) + 0.16 * np.sin(2.0 * ph)) * env + air * 0.32
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_acro_whoosh(
    duration_s: float = 0.40,
    *,
    pitch: float = 1.0,
    seed: int = 900,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Stereo-sweeping mid-air flip/spin air whoosh with soft cloth flutter."""
    dur = max(0.14, min(0.85, float(duration_s)))
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    u = t / dur
    p = max(0.75, min(1.35, float(pitch)))
    rng = np.random.default_rng(seed)

    # Arching whoosh envelope with gentle spin pulse
    arch = (np.sin(math.pi * u) ** 1.25) * (0.78 + 0.22 * np.sin(2.0 * math.pi * 2.5 * u))
    wind_l = _fft_bandpass(_pink_noise(n, rng, sr), sr, 320.0 * p, 2400.0 * p, order=1.6)
    wind_r = _fft_bandpass(_pink_noise(n, rng, sr), sr, 360.0 * p, 2600.0 * p, order=1.6)
    # Soft resonant tonal whistle curving through the apex
    f_tone = (280.0 + 340.0 * np.sin(math.pi * u)) * p
    ph = 2.0 * math.pi * np.cumsum(f_tone) / sr
    tone = 0.24 * np.sin(ph) * arch

    # Stereo sweep left <-> right across the spin
    pan_l = 0.65 + 0.35 * np.cos(math.pi * u)
    pan_r = 0.65 - 0.35 * np.cos(math.pi * u)
    out = np.zeros((n, 2), dtype=np.float64)
    out[:, 0] = (wind_l * 0.72 * arch + tone) * pan_l
    out[:, 1] = (wind_r * 0.72 * arch + tone) * pan_r
    peak = float(np.max(np.abs(out)))
    return out / peak if peak > 1e-9 else out


def _synth_acro_land(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Cushioned two-foot sneaker landing impact + subtle pleated skirt flutter."""
    dur = 0.16
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    p = max(0.75, min(1.30, float(pitch)))
    rng = np.random.default_rng(int(round(p * 1000)) + 144)

    f_thud = (132.0 * p) * np.exp(-t / 0.018) + 48.0 * p
    ph = 2.0 * math.pi * np.cumsum(f_thud) / sr
    thud = np.sin(ph) * _env_ad(n, attack_s=0.003, decay_tau_s=0.028, sr=sr)
    sneaker = 0.38 * np.sin(2.0 * math.pi * (330.0 * p) * t) * np.exp(-t / 0.008)
    cloth = _fft_bandpass(_pink_noise(n, rng, sr), sr, 750.0, 2900.0, order=1.6) * _env_ad(
        n, attack_s=0.008, decay_tau_s=0.036, sr=sr
    )
    sig = _fft_lowpass(thud * 0.85 + sneaker + cloth * 0.30, sr, 3000.0, order=1.6)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_bounce_boing(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Soft, plush, charming elastic bounce recoil synced to big landings & hops."""
    dur = 0.26
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    p = max(0.75, min(1.35, float(pitch)))

    # Warm damped spring wobble (smooth pitch undulation around ~195 Hz, silky lowpass)
    wobble = np.sin(2.0 * math.pi * 11.5 * t) * np.exp(-t / 0.11)
    f_inst = (165.0 + 78.0 * (1.0 - np.exp(-t / 0.035)) + 34.0 * wobble) * p
    ph = 2.0 * math.pi * np.cumsum(f_inst) / sr
    env = _env_ad(n, attack_s=0.008, decay_tau_s=0.075, sr=sr) * (0.85 + 0.15 * wobble)
    sig = (0.78 * np.sin(ph) + 0.22 * np.sin(2.0 * ph + 0.3)) * env
    sig = _fft_lowpass(sig, sr, 1150.0, order=1.8)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_sparkle_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Delicate shimmering Eb-maj9 celesta/Rhodes sparkle flourish for poses & reveals."""
    dur = 0.44
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    notes = (
        (0.000, 932.33, 0.26, 0.56, 0.42),   # Bb5
        (0.048, 1174.66, 0.28, 0.58, 0.46),  # D6
        (0.096, 1244.51, 0.30, 0.60, 0.50),  # Eb6
        (0.148, 1396.91, 0.30, 0.62, 0.44),  # F6
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=5.5, tremolo_hz=5.2)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)
    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_sleep_breath(duration_s: float = 0.85, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Gentle sleepy exhale sigh while she is dozing."""
    dur = max(0.35, min(1.4, float(duration_s)))
    n = int(dur * sr)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rng = np.random.default_rng(2026)
    env = np.sin(math.pi * u) ** 1.6
    sigh = _fft_bandpass(_pink_noise(n, rng, sr), sr, 280.0, 1050.0, order=1.8) * env
    peak = float(np.max(np.abs(sigh)))
    return sigh / peak if peak > 1e-9 else sigh


def _synth_eat_chomp(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Crisp cartoon munch/chomp sound for !syötä."""
    dur = 0.14
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(int(round(4100 + pitch * 100)))
    crunch = _fft_bandpass(rng.standard_normal(n), sr, 650.0 * pitch, 2800.0 * pitch, order=2.0)
    crunch *= _env_ad(n, attack_s=0.006, decay_tau_s=0.036, sr=sr)
    bite_f = (220.0 * pitch) * np.exp(-t / 0.045) + 95.0
    bite = np.sin(2.0 * math.pi * np.cumsum(bite_f) / sr) * _env_ad(n, attack_s=0.005, decay_tau_s=0.032, sr=sr)
    sig = 0.65 * crunch + 0.55 * bite
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_poop_plop(pitch: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Comical cartoon toot + wet plop for !pasko."""
    dur = 0.34
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(int(round(5200 + pitch * 100)))
    # Soft comical bass buzz followed by a bubbly drop plop
    f_buzz = (112.0 * pitch) * (1.0 - 0.36 * (t / dur)) + 16.0 * np.sin(2.0 * math.pi * 24.0 * t)
    ph_b = 2.0 * math.pi * np.cumsum(np.maximum(45.0, f_buzz)) / sr
    buzz = (0.62 * np.sin(ph_b) + 0.28 * np.sin(2.0 * ph_b) + 0.12 * np.sin(3.0 * ph_b))
    buzz *= _env_ad(n, attack_s=0.014, decay_tau_s=0.095, sr=sr)

    plop_start = int(0.16 * sr)
    plop_n = max(64, n - plop_start)
    tp = np.arange(plop_n, dtype=np.float64) / sr
    f_plop = (180.0 + 340.0 * (1.0 - np.exp(-tp / 0.035))) * pitch
    plop = np.sin(2.0 * math.pi * np.cumsum(f_plop) / sr) * _env_ad(plop_n, attack_s=0.004, decay_tau_s=0.042, sr=sr)
    splash = _fft_bandpass(rng.standard_normal(plop_n), sr, 420.0, 1800.0) * _env_ad(plop_n, attack_s=0.005, decay_tau_s=0.028, sr=sr)

    sig = buzz * 0.72
    sig[plop_start:] += (plop * 0.78 + splash * 0.25)
    sig = _fft_lowpass(sig, sr, 2400.0, order=1.6)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_pee_stream(duration_s: float = 1.2, seed: int = 700, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Gentle trickling/splashing liquid stream for !kuse."""
    dur = max(0.25, min(2.4, float(duration_s)))
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)
    noise = _pink_noise(n, rng, sr)
    stream = _fft_bandpass(noise, sr, 950.0, 4600.0, order=1.8)
    # Gentle bubbling modulation so it sounds like water splashing on a surface
    mod = 0.72 + 0.28 * np.sin(2.0 * math.pi * 6.5 * t + 0.4 * np.sin(2.0 * math.pi * 1.9 * t))
    env = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (dur - t) / 0.10)
    sig = stream * mod * env
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


# ---------------------------------------------------------------------------
# Storyboard -> SoundEvent Timeline Extraction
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
        "waifu_wave",
        "waifu_startled",
        "waifu_sleep",
        "waifu_whee",
        "waifu_tada",
        "waifu_done",
        "waifu_click",
    }
)


_STRIDE_PX = 54.0  # on-screen distance between two footsteps
_ACRO_POSE_SET = frozenset({"backflip", "cartwheel", "handstand", "headstand", "twirl"})


def _screen_x_to_pan(cursor_pos: tuple[int, int] | None, screen_w: int) -> float:
    if cursor_pos is None or screen_w <= 0:
        return 0.0
    norm = (cursor_pos[0] / float(screen_w)) * 2.0 - 1.0
    return max(-0.42, min(0.42, norm * 0.42))


def _waifu_pan(kf: Any, screen_w: int) -> float:
    wx = getattr(kf, "waifu_x", None)
    if wx is None:
        return 0.18
    return _screen_x_to_pan((int(wx), 0), screen_w)


def _match_voice_to_speech(
    speech: str | None,
    pose: str,
    *,
    used_kyaa: bool = False,
) -> str | None:
    """Match the waifu's speech balloon text and pose to the exact voice line."""
    s = (speech or "").lower()
    if pose == "sleep" or "zzz" in s:
        return "waifu_sleep"
    if pose == "startled" or "oho" in s or "hereillä" in s:
        return "waifu_startled"
    if pose == "wave" or "moi" in s:
        return "waifu_wave"
    if pose == "cartwheel" or "wiii" in s or "kärrynpyörä" in s:
        return "waifu_whee"
    if pose in {"handstand", "headstand"} or "käsilläseisonta" in s or "päälläseisonta" in s:
        return "waifu_tada"
    if pose == "backflip" or "kyaa" in s or "voltti" in s:
        return "waifu_kyaa"
    if pose == "twirl" or "pyörähdys" in s:
        return "waifu_ehehe"
    if pose == "sad" or "virhe" in s:
        return "waifu_error"
    if "ara" in s or pose == "ara":
        return "waifu_ara"
    if "nyaa" in s:
        return "waifu_nyaa"
    if "owo" in s:
        return "waifu_owo"
    if "mmh" in s or pose == "shy":
        return "waifu_mmm"
    if "ehehe" in s:
        return "waifu_ehehe"
    if "hai" in s:
        return "waifu_hai"
    if "valmis" in s or pose == "happy":
        return "waifu_done" if used_kyaa else "waifu_kyaa"
    if "klik" in s or "noin" in s or "tuossa" in s:
        return "waifu_click"
    if "uwu" in s:
        return "waifu_uwu"
    return None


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
    """Extract frame-accurate cues with neural waifu voices & action SFX matched tightly to motion."""
    events: list[SoundEvent] = []
    if not keyframes or not frame_starts_s:
        return events

    n = min(len(keyframes), len(frame_starts_s))
    first_kf = keyframes[0]
    first_pose = getattr(first_kf, "waifu_pose", "idle")
    first_speech = getattr(first_kf, "waifu_speech", None)
    has_window_launch = any(not getattr(k, "show_active_window", True) for k in keyframes[:n]) and any(
        getattr(k, "show_active_window", True) for k in keyframes[:n]
    )

    if crt_enabled:
        events.append(SoundEvent(time_s=0.0, kind="crt_degauss", pan=0.0, gain=0.15))
    events.append(SoundEvent(time_s=0.04, kind="hdd_seek", pan=-0.22, gain=0.075, duration_s=0.20))

    last_waifu_t = -1.0
    last_waifu_kind: str | None = None
    used_kyaa = False
    emitted_startup = False
    emitted_intro_uwu = False

    def _emit_waifu(
        t_pos: float,
        kind: str,
        *,
        pan: float = 0.18,
        gain: float = 0.96,
        min_gap: float = 0.42,
    ) -> bool:
        nonlocal last_waifu_t, last_waifu_kind, used_kyaa, emitted_intro_uwu
        if not waifu_enabled:
            return False
        if (t_pos - last_waifu_t) < min_gap:
            return False
        if kind == last_waifu_kind and (t_pos - last_waifu_t) < 1.65:
            return False
        events.append(SoundEvent(time_s=t_pos, kind=kind, pan=pan, gain=gain))
        last_waifu_t = t_pos
        last_waifu_kind = kind
        if kind == "waifu_kyaa":
            used_kyaa = True
        if kind == "waifu_uwu":
            emitted_intro_uwu = True
        return True

    if is_error:
        events.append(SoundEvent(time_s=0.10, kind="xp_error", pan=0.0, gain=0.28))
        _emit_waifu(0.24, "waifu_error", pan=_waifu_pan(first_kf, screen_w), gain=1.00, min_gap=0.0)
        emitted_startup = True
    else:
        if not has_window_launch:
            events.append(SoundEvent(time_s=0.05, kind="xp_startup", pan=0.0, gain=0.25))
            emitted_startup = True
        # Match opening away reaction (sleep / wave / startled) instead of generic voice
        if first_pose == "sleep":
            events.append(
                SoundEvent(
                    time_s=0.16,
                    kind="sleep_breath",
                    pan=_waifu_pan(first_kf, screen_w),
                    gain=0.11,
                    duration_s=0.80,
                )
            )
            _emit_waifu(0.24, "waifu_sleep", pan=_waifu_pan(first_kf, screen_w), gain=0.92, min_gap=0.0)
        elif first_pose == "wave":
            _emit_waifu(0.14, "waifu_wave", pan=_waifu_pan(first_kf, screen_w), gain=0.98, min_gap=0.0)
        elif first_pose == "startled":
            w_p = _waifu_pan(first_kf, screen_w)
            events.append(SoundEvent(time_s=0.10, kind="acro_jump", pan=w_p, gain=0.15, pitch=1.18))
            _emit_waifu(0.06, "waifu_startled", pan=w_p, gain=0.98, min_gap=0.0)
            if 0.49 < total_duration_s - 0.04:
                events.append(SoundEvent(time_s=0.49, kind="acro_land", pan=w_p, gain=0.16, pitch=1.08))
                events.append(SoundEvent(time_s=0.50, kind="bounce_boing", pan=w_p, gain=0.13, pitch=1.12))
        elif not has_window_launch:
            opening_voice = _match_voice_to_speech(first_speech, first_pose) or "waifu_uwu"
            _emit_waifu(0.22, opening_voice, pan=_waifu_pan(first_kf, screen_w), gain=1.00, min_gap=0.0)

    last_balloon_t = -1.0
    last_scroll_tick_t = -1.0
    last_hdd_scroll_t = -1.0
    last_hover_t = -1.0
    walked_px = 0.0
    step_idx = 0
    gallery_click_idx = 0
    scroll_voice_idx = 0
    point_voice_idx = 0

    glide_start_t: float | None = None
    glide_dist = 0.0

    for i in range(n):
        kf = keyframes[i]
        t = float(frame_starts_s[i])
        prev = keyframes[i - 1] if i > 0 else None
        next_t = float(frame_starts_s[i + 1]) if i + 1 < n else total_duration_s
        pan_cur = _screen_x_to_pan(getattr(kf, "cursor_pos", None), screen_w)
        w_pan = _waifu_pan(kf, screen_w)
        emitted_waifu = False

        # --- Cursor glide swish ---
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
                swish_gain = min(0.06, 0.030 + glide_dist / 8000.0)
                events.append(
                    SoundEvent(
                        time_s=glide_start_t,
                        kind="mouse_glide",
                        pan=w_pan if waifu_enabled else pan_cur,
                        gain=swish_gain,
                        duration_s=glide_dur,
                    )
                )
            glide_start_t = None
            glide_dist = 0.0

        # --- Subtle UI hover micro-tick ---
        entered_hover = (
            (getattr(kf, "close_hovered", False) and not getattr(prev, "close_hovered", False))
            or (bool(getattr(kf, "gallery_hover", None)) and not bool(getattr(prev, "gallery_hover", None)))
            or (getattr(kf, "scrollbar_hover", False) and not getattr(prev, "scrollbar_hover", False))
        )
        if prev is not None and entered_hover and (t - last_hover_t) >= 0.25:
            events.append(SoundEvent(time_s=t, kind="cursor_hover", pan=pan_cur, gain=0.055))
            last_hover_t = t

        # --- Taskbar button click to raise covered window ---
        if (
            prev is not None
            and getattr(kf, "closing_window_visible", False)
            and getattr(kf, "closing_window_raised", True)
            and not getattr(prev, "closing_window_raised", True)
        ):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.18))
            events.append(SoundEvent(time_s=t + 0.015, kind="taskbar_click", pan=pan_cur, gain=0.18))

        # --- Close old window [X] click & vanish swoosh ---
        if getattr(kf, "close_pressed", False) and (prev is None or not getattr(prev, "close_pressed", False)):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.20))
            events.append(SoundEvent(time_s=t + 0.014, kind="xp_nav_click", pan=pan_cur, gain=0.19))
            if _emit_waifu(t + 0.02, "waifu_click", pan=w_pan, gain=0.94, min_gap=0.45):
                emitted_waifu = True

        if (
            prev is not None
            and getattr(prev, "closing_window_visible", False)
            and not getattr(kf, "closing_window_visible", False)
        ):
            events.append(SoundEvent(time_s=t, kind="mouse_up", pan=pan_cur, gain=0.14))
            events.append(SoundEvent(time_s=t + 0.010, kind="window_close", pan=pan_cur, gain=0.20))

        # --- Desktop icon double-click launch ---
        if getattr(kf, "selected_icon_id", None) and (
            prev is None or getattr(prev, "selected_icon_id", None) != getattr(kf, "selected_icon_id", None)
        ):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.20))
            events.append(SoundEvent(time_s=t + 0.055, kind="mouse_up", pan=pan_cur, gain=0.14))
            events.append(SoundEvent(time_s=t + 0.11, kind="mouse_down", pan=pan_cur, gain=0.22))
            events.append(SoundEvent(time_s=t + 0.125, kind="xp_nav_click", pan=pan_cur, gain=0.20))
            events.append(SoundEvent(time_s=t + 0.14, kind="hdd_seek", pan=-0.20, gain=0.08, duration_s=0.18))
            if _emit_waifu(t + 0.08, "waifu_click", pan=w_pan, gain=0.94, min_gap=0.48):
                emitted_waifu = True

        # --- Classic XP wireframe zoom-open & active window appearance ---
        if getattr(kf, "zoom_rect", None) is not None and (
            prev is None or getattr(prev, "zoom_rect", None) is None
        ):
            events.append(SoundEvent(time_s=t, kind="window_open", pan=pan_cur, gain=0.22))

        if (
            prev is not None
            and getattr(kf, "show_active_window", True)
            and not getattr(prev, "show_active_window", True)
        ):
            if not emitted_startup:
                events.append(SoundEvent(time_s=t, kind="xp_startup", pan=0.0, gain=0.25))
                emitted_startup = True
            if is_error:
                events.append(SoundEvent(time_s=t + 0.04, kind="xp_error", pan=0.0, gain=0.26))
            elif not emitted_intro_uwu and kf.waifu_pose not in _ACRO_POSE_SET:
                if _emit_waifu(t + 0.08, "waifu_uwu", pan=w_pan, gain=0.98, min_gap=0.42):
                    emitted_waifu = True

        # --- Floor contacts synced to actual travel ---
        cur_wx = getattr(kf, "waifu_x", None)
        prev_wx = getattr(prev, "waifu_x", None) if prev is not None else None
        if (
            waifu_enabled
            and cur_wx is not None
            and prev_wx is not None
            and kf.waifu_pose not in _ACRO_POSE_SET
        ):
            walked_px += abs(cur_wx - prev_wx)
            if walked_px >= _STRIDE_PX:
                walked_px = 0.0
                step_pitch = 0.94 if (step_idx % 2 == 0) else 1.08
                step_idx += 1
                gain = 0.07 if kf.waifu_pose == "handwalk" else 0.12
                events.append(SoundEvent(time_s=t, kind="footstep", pan=w_pan, gain=gain, pitch=step_pitch))

        # --- Picture & Fax Viewer click + voice reaction ---
        if kf.gallery_pressed and (prev is None or prev.gallery_pressed != kf.gallery_pressed):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.20))
            events.append(SoundEvent(time_s=t + 0.012, kind="xp_nav_click", pan=pan_cur, gain=0.19))
            matched = _match_voice_to_speech(kf.waifu_speech, kf.waifu_pose, used_kyaa=used_kyaa)
            click_kind = matched or ("waifu_hai", "waifu_click", "waifu_nyaa", "waifu_ara", "waifu_uwu")[
                gallery_click_idx % 5
            ]
            gallery_click_idx += 1
            if _emit_waifu(t + 0.02, click_kind, pan=w_pan, gain=0.95, min_gap=0.38):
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
            events.append(SoundEvent(time_s=t + 0.03, kind="sparkle_chime", pan=pan_cur, gain=0.11))
            if kf.waifu_pose == "point":
                matched = _match_voice_to_speech(kf.waifu_speech, kf.waifu_pose, used_kyaa=used_kyaa)
                present_kind = matched or ("waifu_owo" if (kf.photo_index % 2 == 1) else "waifu_nyaa")
                if _emit_waifu(t + 0.36, present_kind, pan=w_pan, gain=0.96, min_gap=0.38):
                    emitted_waifu = True

        # --- Luna vertical scrollbar grab & drag ---
        if kf.scrollbar_pressed and (prev is None or not prev.scrollbar_pressed):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.19))
            last_scroll_tick_t = t - 0.04
            matched = _match_voice_to_speech(kf.waifu_speech, kf.waifu_pose, used_kyaa=used_kyaa)
            scroll_kind = matched or ("waifu_ehehe", "waifu_mmm", "waifu_nyaa")[scroll_voice_idx % 3]
            scroll_voice_idx += 1
            if _emit_waifu(t + 0.05, scroll_kind, pan=w_pan, gain=0.94, min_gap=0.52):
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
                        gain=0.095,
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
            events.append(SoundEvent(time_s=t, kind="mouse_up", pan=pan_cur, gain=0.14))

        # --- Waifu acrobatic moves (exact takeoff, spin whoosh, voice, landing thud & bounce!) ---
        if prev is not None and kf.waifu_pose in _ACRO_POSE_SET and prev.waifu_pose != kf.waifu_pose:
            # (voice_kind, jump_dt, whoosh_dt, whoosh_dur, land_dt, add_sparkle, bounce_pitch)
            acro_spec = {
                "backflip": ("waifu_kyaa", 0.13, 0.18, 0.44, 0.66, False, 0.94),
                "cartwheel": ("waifu_whee", 0.09, 0.12, 0.42, 0.56, False, 1.06),
                "handstand": ("waifu_tada", 0.04, 0.08, 0.24, 1.06, True, 1.02),
                "twirl": ("waifu_ehehe", 0.10, 0.13, 0.40, 0.57, True, 1.12),
            }
            balance_pose = kf.waifu_pose in {"handstand", "headstand"}
            v_kind, jump_dt, whoosh_dt, whoosh_dur, land_dt, add_sparkle, b_pitch = acro_spec[
                "handstand" if balance_pose else kf.waifu_pose
            ]
            events.append(SoundEvent(time_s=t + jump_dt, kind="acro_jump", pan=w_pan, gain=0.18, pitch=b_pitch))
            events.append(
                SoundEvent(
                    time_s=t + whoosh_dt,
                    kind="acro_whoosh",
                    pan=w_pan,
                    gain=0.17,
                    duration_s=whoosh_dur,
                    pitch=b_pitch,
                )
            )
            if add_sparkle:
                sp_dt = 0.26 if balance_pose else 0.18
                events.append(SoundEvent(time_s=t + sp_dt, kind="sparkle_chime", pan=w_pan, gain=0.16))
            voice_dt = 0.22 if balance_pose else 0.04
            if _emit_waifu(t + voice_dt, v_kind, pan=w_pan, gain=0.98, min_gap=0.32):
                emitted_waifu = True
            if t + land_dt < total_duration_s - 0.04:
                events.append(
                    SoundEvent(time_s=t + land_dt, kind="acro_land", pan=w_pan, gain=0.22, pitch=b_pitch)
                )
                events.append(
                    SoundEvent(
                        time_s=t + land_dt + 0.012,
                        kind="bounce_boing",
                        pan=w_pan,
                        gain=0.16,
                        pitch=b_pitch,
                    )
                )

        # --- Away wake-up startled & wave transitions mid-storyboard ---
        elif prev is not None and kf.waifu_pose == "startled" and prev.waifu_pose != "startled":
            events.append(SoundEvent(time_s=t + 0.10, kind="acro_jump", pan=w_pan, gain=0.16, pitch=1.20))
            if _emit_waifu(t + 0.03, "waifu_startled", pan=w_pan, gain=0.98, min_gap=0.28):
                emitted_waifu = True
            if t + 0.49 < total_duration_s - 0.04:
                events.append(SoundEvent(time_s=t + 0.49, kind="acro_land", pan=w_pan, gain=0.17, pitch=1.10))
                events.append(SoundEvent(time_s=t + 0.50, kind="bounce_boing", pan=w_pan, gain=0.14, pitch=1.14))

        elif prev is not None and kf.waifu_pose == "wave" and prev.waifu_pose != "wave":
            if _emit_waifu(t + 0.05, "waifu_wave", pan=w_pan, gain=0.96, min_gap=0.35):
                emitted_waifu = True

        # --- Waifu care actions: !syötä (eat), !pasko (poop), !kuse (pee) ---
        elif kf.waifu_pose == "eat":
            chomp_pitch = 0.94 + (i % 3) * 0.08
            events.append(SoundEvent(time_s=t + 0.04, kind="eat_chomp", pan=w_pan, gain=0.22, pitch=chomp_pitch))
            if prev is None or prev.waifu_pose != "eat":
                if _emit_waifu(t + 0.14, "waifu_mmm", pan=w_pan, gain=0.95, min_gap=0.45):
                    emitted_waifu = True

        elif kf.waifu_pose == "poop":
            if prev is None or prev.waifu_pose != "poop" or getattr(kf, "prop_kind", None) == "poop_drop":
                plop_pitch = 0.92 if (i % 2 == 0) else 1.06
                events.append(SoundEvent(time_s=t + 0.08, kind="poop_plop", pan=w_pan, gain=0.26, pitch=plop_pitch))

        elif kf.waifu_pose == "pee" and (prev is None or prev.waifu_pose != "pee"):
            pee_dur = max(0.4, min(1.8, (next_t - t) * 3.6))
            events.append(SoundEvent(time_s=t + 0.03, kind="pee_stream", pan=w_pan, gain=0.20, duration_s=pee_dur))
            if _emit_waifu(t + 0.18, "waifu_ehehe", pan=w_pan, gain=0.90, min_gap=0.45):
                emitted_waifu = True

        # --- Waifu finale celebration (hop takeoff + tada + celebratory voice + landing bounce!) ---
        elif prev is not None and kf.waifu_pose == "happy" and prev.waifu_pose != "happy":
            events.append(SoundEvent(time_s=t, kind="xp_tada", pan=0.0, gain=0.25))
            events.append(SoundEvent(time_s=t + 0.12, kind="acro_jump", pan=w_pan, gain=0.16, pitch=1.10))
            if t + 0.49 < total_duration_s - 0.04:
                events.append(SoundEvent(time_s=t + 0.49, kind="acro_land", pan=w_pan, gain=0.20, pitch=1.02))
                events.append(SoundEvent(time_s=t + 0.50, kind="bounce_boing", pan=w_pan, gain=0.15, pitch=1.05))
            finale_voice = "waifu_done" if used_kyaa else "waifu_kyaa"
            if _emit_waifu(t + 0.04, finale_voice, pan=w_pan, gain=1.00, min_gap=0.30):
                emitted_waifu = True
                if t + 1.15 < total_duration_s - 0.25:
                    _emit_waifu(t + 1.10, "waifu_uwu", pan=w_pan, gain=0.96, min_gap=0.80)

        # --- Waifu expressive presenting poses matched directly to speech text ---
        elif prev is not None and kf.waifu_pose == "ara" and prev.waifu_pose != "ara":
            if _emit_waifu(t + 0.04, "waifu_ara", pan=w_pan, gain=0.98, min_gap=0.45):
                emitted_waifu = True
        elif prev is not None and kf.waifu_pose == "shy" and prev.waifu_pose != "shy":
            if _emit_waifu(t + 0.04, "waifu_mmm", pan=w_pan, gain=0.96, min_gap=0.45):
                emitted_waifu = True
        elif prev is not None and kf.waifu_pose == "point" and prev.waifu_pose != "point":
            # Don't speak a random voice when merely walking up to a desktop icon right before double-clicking it
            if getattr(kf, "show_active_window", True):
                matched = _match_voice_to_speech(kf.waifu_speech, kf.waifu_pose, used_kyaa=used_kyaa)
                p_kind = matched or ("waifu_nyaa", "waifu_owo", "waifu_ara", "waifu_mmm")[point_voice_idx % 4]
                point_voice_idx += 1
                if _emit_waifu(t + 0.04, p_kind, pan=w_pan, gain=0.96, min_gap=0.45):
                    emitted_waifu = True

        # --- Speech-driven cue when balloon changes without a pose change (e.g., "UwU! Katsotaan!", error retry) ---
        if (
            not emitted_waifu
            and prev is not None
            and kf.waifu_speech
            and kf.waifu_speech != prev.waifu_speech
        ):
            if is_error:
                if _emit_waifu(t + 0.04, "waifu_owo", pan=w_pan, gain=0.94, min_gap=0.55):
                    emitted_waifu = True
            else:
                speech_voice = _match_voice_to_speech(kf.waifu_speech, kf.waifu_pose, used_kyaa=used_kyaa)
                if speech_voice and (not emitted_intro_uwu or speech_voice != "waifu_click"):
                    if _emit_waifu(t + 0.04, speech_voice, pan=w_pan, gain=0.95, min_gap=0.55):
                        emitted_waifu = True

        # --- Subtle balloon pop when speech updates without a voice cue ---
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
            events.append(SoundEvent(time_s=t, kind="xp_balloon_pop", pan=w_pan, gain=0.085))
            last_balloon_t = t

        if i == n - 1 and glide_start_t is not None and glide_dist >= 18.0:
            events.append(
                SoundEvent(
                    time_s=glide_start_t,
                    kind="mouse_glide",
                    pan=w_pan if waifu_enabled else pan_cur,
                    gain=min(0.06, 0.030 + glide_dist / 8000.0),
                    duration_s=max(0.08, next_t - glide_start_t),
                )
            )

    events.sort(key=lambda e: e.time_s)
    return events


# ---------------------------------------------------------------------------
# Full Soundtrack Mixer (Clean Headroom + Smooth Sidechain Ducking + WAV)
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
    """Synthesize a clean, undistorted stereo float64 soundtrack with neural waifu voice lines."""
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
            elif name == "window_open":
                arr = _synth_window_open(sr=sr)
            elif name == "window_close":
                arr = _synth_window_close(sr=sr)
            elif name == "taskbar_click":
                arr = _synth_taskbar_click(sr=sr)
            elif name == "cursor_hover":
                arr = _synth_cursor_hover(sr=sr)
            elif name == "sparkle_chime":
                arr = _synth_sparkle_chime(sr=sr)
            elif name == "mouse_down":
                arr = _synth_mouse_click(press=True, sr=sr)
            elif name == "mouse_up":
                arr = _synth_mouse_click(press=False, sr=sr)
            else:
                arr = np.zeros(0, dtype=np.float64)
            cache[name] = arr
        return arr

    # Track active voice end sample so overlapping voices smoothly crossfade instead of colliding
    last_voice_end = 0
    for idx, ev in enumerate(events):
        if ev.kind in _WAIFU_EVENT_KINDS:
            voice_sig = _get(ev.kind)
            start_idx = int(round(ev.time_s * sr))
            if start_idx < last_voice_end and start_idx > 0:
                fade_len = min(int(0.06 * sr), start_idx)
                waifu_bus[start_idx - fade_len : start_idx] *= np.linspace(1.0, 0.0, fade_len)[:, None]
                waifu_bus[start_idx:last_voice_end] = 0.0
            _mix_into(waifu_bus, ev.time_s, voice_sig, gain=ev.gain, pan=ev.pan, sr=sr)
            last_voice_end = min(n_samples, start_idx + len(voice_sig))
        elif ev.kind == "mouse_glide":
            sig = _synth_mouse_pad_swish(ev.duration_s or 0.25, seed=300 + idx, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "scroll_tick":
            sig = _synth_scroll_tick(pitch=ev.pitch, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "footstep":
            sig = _synth_footstep(pitch=ev.pitch, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "acro_jump":
            sig = _synth_acro_jump(pitch=ev.pitch, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "acro_whoosh":
            sig = _synth_acro_whoosh(ev.duration_s or 0.40, pitch=ev.pitch, seed=900 + idx, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "acro_land":
            sig = _synth_acro_land(pitch=ev.pitch, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "bounce_boing":
            sig = _synth_bounce_boing(pitch=ev.pitch, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "sleep_breath":
            sig = _synth_sleep_breath(ev.duration_s or 0.85, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "eat_chomp":
            sig = _synth_eat_chomp(pitch=ev.pitch, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "poop_plop":
            sig = _synth_poop_plop(pitch=ev.pitch, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "pee_stream":
            sig = _synth_pee_stream(ev.duration_s or 1.2, seed=700 + idx, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "hdd_seek":
            sig = _synth_hdd_seek_burst(ev.duration_s or 0.20, seed=500 + idx, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind in ("crt_degauss", "mouse_down", "mouse_up", "cursor_hover", "taskbar_click"):
            _mix_into(hw_bus, ev.time_s, _get(ev.kind), gain=ev.gain, pan=ev.pan, sr=sr)
        else:
            _mix_into(xp_bus, ev.time_s, _get(ev.kind), gain=ev.gain, pan=ev.pan, sr=sr)

    bg_mix = hw_bus + _apply_stereo_room(xp_bus, sr=sr, wet=0.18)

    if waifu_enabled and float(np.max(np.abs(waifu_bus))) > 1e-6:
        waifu_env = _smooth_envelope(0.5 * (waifu_bus[:, 0] + waifu_bus[:, 1]), window_ms=40.0, sr=sr)
        duck = (1.0 - 0.55 * np.minimum(1.0, waifu_env * 2.5))[:, None]
        waifu_polished = _apply_stereo_room(waifu_bus, sr=sr, wet=0.10)
        mix = bg_mix * duck + waifu_polished
    else:
        mix = bg_mix

    # Clean, linear peak normalization to -1.2 dBFS (zero waveshaping distortion!)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    target_peak = 0.87 if waifu_enabled else 0.78
    if peak > 1e-6:
        mix = mix * (target_peak / peak)

    fade_in = min(n_samples // 4, int(0.012 * sr))
    fade_out = min(n_samples // 3, int(0.090 * sr))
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
