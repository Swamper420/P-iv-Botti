"""Zero-dependency procedural audio synthesizer for 4:3 Windows XP CRT desktop videos.

Generates a synchronized 44.1 kHz stereo WAV soundtrack using pure NumPy DSP:
- Subtle vintage CRT monitor hum, PC tower fan bed, and CRT power-on degauss thump
- Classic 2000s Windows XP-inspired electric-piano chimes (open, error chord,
  Explorer navigation click, taskbar balloon pop, completion chime)
- Tactile beige ball-mouse microswitch clicks, cloth mouse-pad glide swish,
  scrollbar drag ratchets, and 7200 RPM IDE hard-drive seek chatter
- Optional cute formant-synthesized anime desktop waifu vocal chirps synced to
  her poses and speech balloons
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


def _fft_highpass(x: np.ndarray, sr: int, cutoff_hz: float, order: float = 2.0) -> np.ndarray:
    n = len(x)
    if n < 4 or cutoff_hz <= 0:
        return x.copy()
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(x)
    safe_f = np.maximum(freqs, 1e-6)
    gain = 1.0 / np.sqrt(1.0 + (cutoff_hz / safe_f) ** (2.0 * order))
    gain[0] = 0.0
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


def _formant_filter(
    x: np.ndarray,
    sr: int,
    formants: Sequence[tuple[float, float, float]],
) -> np.ndarray:
    """Shape a harmonic source through vocal-tract formant resonances (freq, bw, gain)."""
    n = len(x)
    if n < 4:
        return x.copy()
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(x)
    response = np.zeros_like(freqs)
    for f0, bw, g in formants:
        half_bw = max(15.0, bw * 0.5)
        response += g / np.sqrt(1.0 + ((freqs - f0) / half_bw) ** 2)
    # Roll off sub-bass and harsh air above 5.5 kHz
    hp = 1.0 / np.sqrt(1.0 + (220.0 / np.maximum(freqs, 1.0)) ** 4)
    hp[0] = 0.0
    lp = 1.0 / np.sqrt(1.0 + (freqs / 5200.0) ** 4)
    out = np.fft.irfft(spec * response * hp * lp, n=n)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1e-9:
        out = out / peak
    return out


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
    # Short anti-click tail fade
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
    # Prime-spaced stereo reflections (delay_ms, l_gain, r_gain, cross_feed)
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
    # Warm high-frequency damping on the room tail
    rev[:, 0] = _fft_lowpass(rev[:, 0], sr, 3600.0, order=1.5)
    rev[:, 1] = _fft_lowpass(rev[:, 1], sr, 3600.0, order=1.5)
    return bus + rev * wet


# ---------------------------------------------------------------------------
# Individual Sound Synthesizers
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

    # Soft PC tower fan / PSU air flow (gentle warm pink noise band)
    fan_l = _fft_bandpass(_pink_noise(n_samples, rng, sr), sr, 120.0, 620.0, order=1.8)
    fan_r = _fft_bandpass(_pink_noise(n_samples, rng, sr), sr, 130.0, 600.0, order=1.8)
    bed = np.zeros((n_samples, 2), dtype=np.float64)
    bed[:, 0] = fan_l * 0.022
    bed[:, 1] = fan_r * 0.022

    if crt_enabled:
        # Cozy European 50 Hz mains + subtle 100 Hz / 150 Hz CRT transformer hum
        breath = 1.0 + 0.06 * np.sin(2.0 * math.pi * 0.35 * t)
        hum = (
            0.011 * np.sin(2.0 * math.pi * 50.0 * t)
            + 0.0055 * np.sin(2.0 * math.pi * 100.0 * t + 0.4)
            + 0.0022 * np.sin(2.0 * math.pi * 150.0 * t + 1.1)
        ) * breath
        bed[:, 0] += hum
        bed[:, 1] += hum

    return bed


def _synth_crt_degauss(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Iconic beige CRT monitor power-button click + magnetic degauss 'BZZZ-wumm' thump."""
    dur = 0.30
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(1999)

    # 1. Tactile heavy plastic power switch clunk right at t=0
    clunk_n = int(0.022 * sr)
    clunk_t = np.arange(clunk_n, dtype=np.float64) / sr
    clunk_noise = _fft_bandpass(rng.standard_normal(clunk_n), sr, 700.0, 3200.0)
    clunk = (
        clunk_noise * np.exp(-clunk_t / 0.004) * 0.45
        + np.sin(2.0 * math.pi * 320.0 * clunk_t) * np.exp(-clunk_t / 0.007) * 0.55
    )

    # 2. Magnetic degauss coil damped 50 Hz buzz + metallic shadow-mask ring
    atk = np.minimum(1.0, t / 0.008)
    coil_env = atk * np.exp(-t / 0.075)
    freq_drop = 50.0 + 18.0 * np.exp(-t / 0.04)
    phase = 2.0 * math.pi * np.cumsum(freq_drop) / sr
    coil = (
        0.58 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase + 0.3)
        + 0.16 * np.sin(3.0 * phase + 0.9)
        + 0.09 * np.sin(5.0 * phase)
    ) * coil_env

    # Subtle shadow-mask metallic spring "boing" overtone
    spring_env = atk * np.exp(-t / 0.055)
    spring = (
        0.14 * np.sin(2.0 * math.pi * 540.0 * t)
        + 0.08 * np.sin(2.0 * math.pi * 830.0 * t)
    ) * spring_env

    sig = coil + spring
    sig[:clunk_n] += clunk * 0.65
    tail = int(0.025 * sr)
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
        # Gentle DX7-style FM modulation index decaying fast for glassy attack -> warm sustain
        mod = (brightness * 0.65) * fm_env * np.sin(2.0 * math.pi * (2.0 * f) * t)
        carrier = np.sin(2.0 * math.pi * f * t + mod)
        harm2 = 0.24 * np.sin(2.0 * math.pi * 2.0 * f * t) * np.exp(-t / (dur_s * 0.24))
        harm3 = 0.09 * np.sin(2.0 * math.pi * 3.0 * f * t) * np.exp(-t / (dur_s * 0.14))
        tine = 0.11 * brightness * np.sin(2.0 * math.pi * 7.0 * f * t) * tine_env
        out[:, ch] = (carrier + harm2 + harm3 + tine) * body_env

    return out


def _synth_xp_startup_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Warm, shimmering 4-note Eb-maj9 arpeggio evoking the 2001 Windows XP desktop chime."""
    dur = 1.05
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    # Lush Eb-maj9 rising arpeggio (Eb4 -> Bb4 -> F5 -> G5) + warm Eb3 bass cushion
    notes = (
        (0.000, 311.13, 0.78, 0.55, 0.55),  # Eb4
        (0.000, 155.56, 0.70, 0.25, 0.24),  # Eb3 warm pad
        (0.088, 466.16, 0.72, 0.62, 0.58),  # Bb4
        (0.180, 698.46, 0.74, 0.72, 0.60),  # F5
        (0.275, 783.99, 0.75, 0.75, 0.56),  # G5
    )
    for start_s, freq, note_dur, bright, amp in notes:
        note = _epiano_note(freq, note_dur, sr=sr, brightness=bright, detune_cents=3.5)
        _mix_into(buf, start_s, note, gain=amp, sr=sr)

    peak = float(np.max(np.abs(buf)))
    return buf / peak if peak > 1e-9 else buf


def _synth_xp_error_chord(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Classic Windows XP Critical Stop / Error unmistakable hollow low-mid chord."""
    dur = 0.42
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    env = _env_ad(n, attack_s=0.004, decay_tau_s=0.11, sr=sr)

    # Clear phone-speaker-audible tense minor/tritone chord (F3, Ab3, B3, D4, F4)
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
    """Signature bubbly Windows XP taskbar notification balloon pop."""
    dur = 0.085
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr

    # Quick upward bubble pitch sweep (390 Hz -> 940 Hz)
    f_inst = 390.0 + 550.0 * (1.0 - np.exp(-t / 0.018))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
    env = _env_ad(n, attack_s=0.003, decay_tau_s=0.022, sr=sr)
    bubble = (np.sin(phase) + 0.18 * np.sin(2.0 * phase)) * env

    # Tiny secondary upper pop sparkle 18ms later
    d = int(0.018 * sr)
    t2 = np.maximum(0.0, t - 0.018)
    pop2 = np.sin(2.0 * math.pi * 1180.0 * t2) * np.exp(-t2 / 0.010)
    pop2[:d] = 0.0

    sig = bubble + 0.30 * pop2
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


def _synth_xp_tada_chime(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Bright ascending 3-note crystalline completion chime (Bb4 -> Eb5 -> G5)."""
    dur = 0.72
    n = int(dur * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    notes = (
        (0.000, 466.16, 0.42, 0.70, 0.48),  # Bb4
        (0.075, 622.25, 0.48, 0.78, 0.56),  # Eb5
        (0.155, 783.99, 0.55, 0.85, 0.62),  # G5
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

    # Ease-in-out speed profile peaks in the middle of the glide
    speed_env = np.sin(math.pi * t) ** 1.45
    tex = _fft_bandpass(rng.standard_normal(n), sr, 480.0, 1650.0, order=2.0)
    # Subtle ball-roller texture modulation (~26 Hz)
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

    # 3-6 organic tiny muffled mechanical actuator seeks inside the burst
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


def _synth_waifu_chirp(mood: str = "point", sr: int = SAMPLE_RATE) -> np.ndarray:
    """Cute formant-filtered 2000s Japanese desktop mascot / OS-tan vocal cue."""
    rng = np.random.default_rng(9001)

    def _syllable(
        f_start: float,
        f_end: float,
        dur_s: float,
        formants: Sequence[tuple[float, float, float]],
    ) -> np.ndarray:
        n = max(64, int(dur_s * sr))
        t = np.arange(n, dtype=np.float64) / sr
        # Smooth expressive anime pitch contour + subtle lively vibrato
        u = t / max(1e-4, dur_s)
        f_inst = f_start + (f_end - f_start) * (u ** 0.82) + 8.0 * np.sin(2.0 * math.pi * 16.0 * t)
        phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
        # Warm vocal-fold harmonic stack (1..6) + tiny airy breath
        src = np.zeros(n, dtype=np.float64)
        for k in range(1, 7):
            src += (1.0 / (k ** 1.15)) * np.sin(k * phase)
        breath = _fft_bandpass(rng.standard_normal(n), sr, 1800.0, 4800.0) * 0.08
        voiced = _formant_filter(src + breath, sr, formants)
        atk = np.minimum(1.0, t / 0.010)
        rel = np.minimum(1.0, (dur_s - t) / max(0.018, dur_s * 0.35))
        return voiced * atk * np.maximum(0.0, rel)

    if mood == "happy":
        # Cheerful 2-syllable musical anime sparkle
        s1 = _syllable(580.0, 760.0, 0.088, ((660.0, 170.0, 1.0), (2100.0, 320.0, 0.55)))
        s2 = _syllable(720.0, 960.0, 0.125, ((720.0, 180.0, 1.0), (2250.0, 320.0, 0.60)))
        gap = np.zeros(int(0.030 * sr), dtype=np.float64)
        sig = np.concatenate((s1 * 0.85, gap, s2))
    elif mood == "click":
        # Tiny playful high pip when she clicks
        sig = _syllable(680.0, 840.0, 0.055, ((680.0, 180.0, 1.0), (2100.0, 320.0, 0.50)))
    elif mood == "error":
        # Gentle cute downward "aww/hups" sigh
        sig = _syllable(520.0, 365.0, 0.21, ((440.0, 150.0, 1.0), (1180.0, 240.0, 0.45)))
    else:
        # "point" / presenting: bright gentle upward chirp
        sig = _syllable(530.0, 740.0, 0.110, ((680.0, 180.0, 1.0), (1950.0, 300.0, 0.52)))

    sig = _fft_lowpass(sig, sr, 3200.0, order=1.8)
    peak = float(np.max(np.abs(sig)))
    return sig / peak if peak > 1e-9 else sig


# ---------------------------------------------------------------------------
# Storyboard -> SoundEvent Timeline Extraction
# ---------------------------------------------------------------------------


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
    """Extract frame-accurate Windows XP, CRT, mouse, HDD, and waifu sound cues."""
    events: list[SoundEvent] = []
    if not keyframes or not frame_starts_s:
        return events

    # 1. Opening CRT power-on degauss + IDE drive spin/seek
    if crt_enabled:
        events.append(SoundEvent(time_s=0.0, kind="crt_degauss", pan=0.0, gain=0.22))
    events.append(SoundEvent(time_s=0.04, kind="hdd_seek", pan=-0.22, gain=0.12, duration_s=0.24))

    # 2. Opening XP chime (startup arpeggio or Critical Stop error chord)
    if is_error:
        events.append(SoundEvent(time_s=0.14, kind="xp_error", pan=0.0, gain=0.44))
        if waifu_enabled:
            events.append(SoundEvent(time_s=0.34, kind="waifu_error", pan=0.32, gain=0.14))
    else:
        events.append(SoundEvent(time_s=0.06, kind="xp_startup", pan=0.0, gain=0.38))

    n = min(len(keyframes), len(frame_starts_s))
    last_balloon_t = -1.0
    last_waifu_point_t = -1.0
    last_scroll_tick_t = -1.0
    last_hdd_scroll_t = -1.0

    # Track contiguous cursor glide spans so we emit one clean smooth mouse-pad swish
    glide_start_t: float | None = None
    glide_dist = 0.0

    for i in range(n):
        kf = keyframes[i]
        t = float(frame_starts_s[i])
        prev = keyframes[i - 1] if i > 0 else None
        next_t = float(frame_starts_s[i + 1]) if i + 1 < n else total_duration_s
        pan_cur = _screen_x_to_pan(getattr(kf, "cursor_pos", None), screen_w)
        emitted_voice_or_chime = False

        # --- Detect cursor glide runs (moving cursor while not dragging scrollbar) ---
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
                swish_gain = min(0.072, 0.038 + glide_dist / 6500.0)
                events.append(
                    SoundEvent(
                        time_s=glide_start_t,
                        kind="mouse_glide",
                        pan=0.28 if waifu_enabled else pan_cur,
                        gain=swish_gain,
                        duration_s=glide_dur,
                    )
                )
            glide_start_t = None
            glide_dist = 0.0

        # --- Picture & Fax Viewer button press & photo switch ---
        if kf.gallery_pressed and (prev is None or prev.gallery_pressed != kf.gallery_pressed):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.32))
            events.append(SoundEvent(time_s=t + 0.012, kind="xp_nav_click", pan=pan_cur, gain=0.30))
            if waifu_enabled:
                events.append(SoundEvent(time_s=t + 0.022, kind="waifu_click", pan=0.34, gain=0.10))
                emitted_voice_or_chime = True

        if prev is not None and kf.photo_index != prev.photo_index:
            events.append(SoundEvent(time_s=t, kind="mouse_up", pan=pan_cur, gain=0.20))
            events.append(
                SoundEvent(
                    time_s=t + 0.018,
                    kind="hdd_seek",
                    pan=-0.20,
                    gain=0.12,
                    duration_s=0.16,
                )
            )
            if waifu_enabled and kf.waifu_pose == "point" and (t - last_waifu_point_t) >= 0.65:
                events.append(SoundEvent(time_s=t + 0.085, kind="waifu_point", pan=0.32, gain=0.12))
                last_waifu_point_t = t
                emitted_voice_or_chime = True

        # --- Luna vertical scrollbar grab, drag ratchets, and release ---
        if kf.scrollbar_pressed and (prev is None or not prev.scrollbar_pressed):
            events.append(SoundEvent(time_s=t, kind="mouse_down", pan=pan_cur, gain=0.28))
            last_scroll_tick_t = t - 0.04

        if kf.scrollbar_pressed and prev is not None and kf.scroll_y != prev.scroll_y:
            scrolling_up = kf.scroll_y < prev.scroll_y
            if (t - last_scroll_tick_t) >= 0.105:
                pitch = 1.18 if scrolling_up else 0.96
                events.append(
                    SoundEvent(
                        time_s=t,
                        kind="scroll_tick",
                        pan=pan_cur,
                        gain=0.14,
                        pitch=pitch,
                    )
                )
                last_scroll_tick_t = t
            if not scrolling_up and (t - last_hdd_scroll_t) >= 0.75:
                events.append(
                    SoundEvent(
                        time_s=t + 0.02,
                        kind="hdd_seek",
                        pan=-0.22,
                        gain=0.09,
                        duration_s=0.15,
                    )
                )
                last_hdd_scroll_t = t

        if not kf.scrollbar_pressed and prev is not None and prev.scrollbar_pressed:
            events.append(SoundEvent(time_s=t, kind="mouse_up", pan=pan_cur, gain=0.18))

        # --- Waifu pose celebrations & XP speech balloon pop ---
        if prev is not None and kf.waifu_pose == "happy" and prev.waifu_pose != "happy":
            events.append(SoundEvent(time_s=t, kind="xp_tada", pan=0.05, gain=0.34))
            if waifu_enabled:
                events.append(SoundEvent(time_s=t + 0.08, kind="waifu_happy", pan=0.32, gain=0.14))
            emitted_voice_or_chime = True

        elif (
            waifu_enabled
            and prev is not None
            and kf.waifu_pose == "point"
            and prev.waifu_pose != "point"
            and (t - last_waifu_point_t) >= 0.85
        ):
            events.append(SoundEvent(time_s=t + 0.025, kind="waifu_point", pan=0.32, gain=0.12))
            last_waifu_point_t = t
            emitted_voice_or_chime = True

        if (
            waifu_enabled
            and not emitted_voice_or_chime
            and i > 0
            and kf.waifu_speech
            and prev is not None
            and kf.waifu_speech != prev.waifu_speech
            and kf.waifu_speech != "Klik!"
            and (t - last_balloon_t) >= 0.55
        ):
            events.append(SoundEvent(time_s=t, kind="xp_balloon_pop", pan=0.26, gain=0.095))
            last_balloon_t = t

        # Flush any open glide at the end of timeline
        if i == n - 1 and glide_start_t is not None and glide_dist >= 18.0:
            events.append(
                SoundEvent(
                    time_s=glide_start_t,
                    kind="mouse_glide",
                    pan=0.28 if waifu_enabled else pan_cur,
                    gain=min(0.072, 0.038 + glide_dist / 6500.0),
                    duration_s=max(0.08, next_t - glide_start_t),
                )
            )

    events.sort(key=lambda e: e.time_s)
    return events


# ---------------------------------------------------------------------------
# Full Soundtrack Mixer & WAV Encoder
# ---------------------------------------------------------------------------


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
    """Synthesize a mastered stereo float64 soundtrack array ``(N, 2)`` in ``[-1, 1]``."""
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

    # Separate dry hardware/ambient bus and wet chime/voice bus for lush room ambience
    dry_bus = _synth_crt_room_bed(n_samples, crt_enabled=crt_enabled, sr=sr)
    wet_bus = np.zeros((n_samples, 2), dtype=np.float64)

    # Cache static one-shot synths for speed
    cache: dict[str, np.ndarray] = {}

    def _get(name: str) -> np.ndarray:
        arr = cache.get(name)
        if arr is None:
            if name == "crt_degauss":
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
            elif name == "waifu_happy":
                arr = _synth_waifu_chirp("happy", sr=sr)
            elif name == "waifu_point":
                arr = _synth_waifu_chirp("point", sr=sr)
            elif name == "waifu_click":
                arr = _synth_waifu_chirp("click", sr=sr)
            elif name == "waifu_error":
                arr = _synth_waifu_chirp("error", sr=sr)
            else:
                arr = np.zeros(0, dtype=np.float64)
            cache[name] = arr
        return arr

    for idx, ev in enumerate(events):
        if ev.kind == "mouse_glide":
            sig = _synth_mouse_pad_swish(ev.duration_s or 0.25, seed=300 + idx, sr=sr)
            _mix_into(dry_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "scroll_tick":
            sig = _synth_scroll_tick(pitch=ev.pitch, sr=sr)
            _mix_into(dry_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind == "hdd_seek":
            sig = _synth_hdd_seek_burst(ev.duration_s or 0.20, seed=500 + idx, sr=sr)
            _mix_into(dry_bus, ev.time_s, sig, gain=ev.gain, pan=ev.pan, sr=sr)
        elif ev.kind in ("crt_degauss", "mouse_down", "mouse_up"):
            _mix_into(dry_bus, ev.time_s, _get(ev.kind), gain=ev.gain, pan=ev.pan, sr=sr)
        else:
            # XP chimes & waifu voice cues get warm early-reflection studio polish
            _mix_into(wet_bus, ev.time_s, _get(ev.kind), gain=ev.gain, pan=ev.pan, sr=sr)

    mix = dry_bus + _apply_stereo_room(wet_bus, sr=sr, wet=0.18)

    # Gentle soft limiter (tanh) + tasteful master peak leveling (-2.5 dBFS ceiling)
    mix = np.tanh(mix * 1.18) / 1.18
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    target_peak = 0.76
    if peak > 1e-6:
        # Never over-boost quiet ambient beds; only boost up to +6 dB or attenuate peaks
        scale = min(2.0, target_peak / peak)
        mix = mix * scale

    # Clean anti-pop fade-in (12ms) and fade-out (90ms)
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
