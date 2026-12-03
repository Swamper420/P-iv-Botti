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
    }
)


_STRIDE_PX = 56.0  # on-screen distance between two footsteps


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
    """Extract frame-accurate cues with the anime waifu's voice lines as main & loudest."""
    events: list[SoundEvent] = []
    if not keyframes or not frame_starts_s:
        return events

    if crt_enabled:
        events.append(SoundEvent(time_s=0.0, kind="crt_degauss", pan=0.0, gain=0.14))
    events.append(SoundEvent(time_s=0.04, kind="hdd_seek", pan=-0.22, gain=0.07, duration_s=0.22))

    last_waifu_t = -1.0
    if is_error:
        events.append(SoundEvent(time_s=0.10, kind="xp_error", pan=0.0, gain=0.28))
        if waifu_enabled:
            events.append(SoundEvent(time_s=0.26, kind="waifu_error", pan=0.14, gain=1.00))
            last_waifu_t = 0.26
    else:
        events.append(SoundEvent(time_s=0.05, kind="xp_startup", pan=0.0, gain=0.26))
        if waifu_enabled:
            events.append(SoundEvent(time_s=0.22, kind="waifu_uwu", pan=0.14, gain=1.00))
            last_waifu_t = 0.22

    n = min(len(keyframes), len(frame_starts_s))
    last_balloon_t = -1.0
    last_scroll_tick_t = -1.0
    last_hdd_scroll_t = -1.0
    walked_px = 0.0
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

        # --- Soft waifu footstep taps, one per stride of actual travel ---
        cur_wx = getattr(kf, "waifu_x", None)
        prev_wx = getattr(prev, "waifu_x", None) if prev is not None else None
        if waifu_enabled and cur_wx is not None and prev_wx is not None:
            walked_px += abs(cur_wx - prev_wx)
            if walked_px >= _STRIDE_PX:
                walked_px = 0.0
                w_pan = _screen_x_to_pan((cur_wx, 0), screen_w)
                events.append(SoundEvent(time_s=t, kind="scroll_tick", pan=w_pan, gain=0.055, pitch=1.35))

        # --- Picture & Fax Viewer click + voice reaction ---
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
            if kf.waifu_pose == "point":
                present_kind = "waifu_owo" if (kf.photo_index % 2 == 1) else "waifu_nyaa"
                if _emit_waifu(t + 0.42, present_kind, gain=0.96, min_gap=0.40):
                    emitted_waifu = True

        # --- Luna vertical scrollbar grab & drag ---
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

        # --- Waifu acrobatic moves (backflip, cartwheel, handstand, twirl) ---
        if (
            prev is not None
            and kf.waifu_pose in ("backflip", "cartwheel", "handstand", "twirl")
            and prev.waifu_pose != kf.waifu_pose
        ):
            acro_voices = {
                "backflip": ("waifu_kyaa", 0.66),
                "cartwheel": ("waifu_ehehe", 0.56),
                "handstand": ("waifu_hai", 0.96),
                "twirl": ("waifu_nyaa", 0.57),
            }
            v_kind, land_dt = acro_voices[kf.waifu_pose]
            w_pan = _screen_x_to_pan((cur_wx, 0), screen_w) if cur_wx is not None else 0.25
            events.append(SoundEvent(time_s=t + 0.08, kind="mouse_move", pan=w_pan, gain=0.14, duration_s=0.16))
            if kf.waifu_pose in ("backflip", "twirl"):
                events.append(SoundEvent(time_s=t + 0.12, kind="xp_tada", pan=0.0, gain=0.22))
            if _emit_waifu(t + 0.05, v_kind, gain=0.98, min_gap=0.35):
                emitted_waifu = True
            if t + land_dt < total_duration_s - 0.05:
                events.append(
                    SoundEvent(time_s=t + land_dt, kind="scroll_tick", pan=w_pan, gain=0.11, pitch=0.72)
                )

        # --- Waifu finale celebration ---
        elif prev is not None and kf.waifu_pose == "happy" and prev.waifu_pose != "happy":
            events.append(SoundEvent(time_s=t, kind="xp_tada", pan=0.0, gain=0.26))
            if _emit_waifu(t + 0.04, "waifu_kyaa", gain=1.00, min_gap=0.30):
                emitted_waifu = True
                if t + 1.15 < total_duration_s - 0.25:
                    _emit_waifu(t + 1.10, "waifu_uwu", gain=1.00, min_gap=0.80)

        # --- Waifu presenting poses ---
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

        # --- Second reaction on error card ---
        if (
            is_error
            and prev is not None
            and kf.waifu_speech
            and kf.waifu_speech != prev.waifu_speech
        ):
            if _emit_waifu(t + 0.04, "waifu_owo", gain=0.94, min_gap=0.55):
                emitted_waifu = True

        # --- Subtle balloon pop when she isn't speaking ---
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
            events.append(SoundEvent(time_s=t, kind="xp_balloon_pop", pan=0.22, gain=0.08))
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
        elif ev.kind == "hdd_seek":
            sig = _synth_hdd_seek_burst(ev.duration_s or 0.20, seed=500 + idx, sr=sr)
            _mix_into(hw_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind in ("crt_degauss", "mouse_down", "mouse_up"):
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
