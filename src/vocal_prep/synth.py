"""Deterministic synthetic benchmark: a recording made the way rec_booth records, with ground truth.

mic = phone( vocal * rir_mouth )                      voice, close to the phone
    + g * phone( rir_room * speaker( beat(t - D(t)) ) )   beat from a Bluetooth speaker
    + noise                                           room tone + mic self-noise

D(t) = base latency + clock drift + one re-buffer step. g sets the
signal-to-echo ratio (SER: voice power / bleed power over voice-active frames).
Every random element comes from numpy's PCG64 with a fixed seed.

Targets written next to each mixture:
  target_dry   phone( vocal )               the voice as a close mic in a dead room would give it
  target_room  phone( vocal * rir_mouth )   the voice exactly as it is inside the mixture
  bleed        the bleed component alone (for the beat-only pause measures)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

from . import align


def rir(fs: int, rt60: float, drr_db: float, seed: int, length_s: float | None = None,
        n_early: int = 6, early_ms: tuple = (1.0, 18.0)) -> np.ndarray:
    """Direct path + seeded early reflections + exponentially decaying noise tail (3 bands)."""
    rng = np.random.default_rng(seed)
    length_s = length_s or min(1.5 * rt60 + 0.05, 2.0)
    n = int(length_s * fs)
    t = np.arange(n) / fs
    noise = rng.standard_normal(n)
    tail = np.zeros(n)
    for lo, hi, scale in ((None, 500, 1.25), (500, 4000, 1.0), (4000, None, 0.55)):
        if lo is None:
            sos = signal.butter(4, hi, "low", fs=fs, output="sos")
        elif hi is None:
            sos = signal.butter(4, lo, "high", fs=fs, output="sos")
        else:
            sos = signal.butter(4, [lo, hi], "band", fs=fs, output="sos")
        tail += signal.sosfilt(sos, noise) * np.exp(-6.9078 * t / (rt60 * scale))
    onset = int(0.004 * fs)
    tail[:onset] *= np.linspace(0, 1, onset) ** 2
    h = np.zeros(n)
    h[0] = 1.0
    er_t = np.sort(rng.uniform(early_ms[0], early_ms[1], n_early)) / 1000
    er_g = rng.uniform(0.25, 0.6, n_early) * np.sign(rng.standard_normal(n_early)) * np.exp(-er_t / 0.02)
    early = np.zeros(n)
    for tt, gg in zip(er_t, er_g):
        early[int(tt * fs)] += gg
    rev = early + tail
    # scale reverberant part to the requested direct-to-reverberant ratio
    rev *= np.sqrt(1.0 / (10 ** (drr_db / 10)) / (np.sum(rev ** 2) + 1e-20))
    return h + rev


def phone(x: np.ndarray, fs: int) -> np.ndarray:
    """Phone microphone colouring: 2nd-order high-pass 90 Hz, +2 dB presence at 4 kHz, low-pass 18 kHz."""
    y = signal.sosfilt(signal.butter(2, 90, "high", fs=fs, output="sos"), x)
    b, a = _peaking(fs, 4000, 2.0, 1.0)
    y = signal.lfilter(b, a, y)
    return signal.sosfilt(signal.butter(4, 18000, "low", fs=fs, output="sos"), y)


def _peaking(fs, f0, gain_db, q):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / fs
    al = np.sin(w) / (2 * q)
    b = np.array([1 + al * A, -2 * np.cos(w), 1 - al * A])
    a = np.array([1 + al / A, -2 * np.cos(w), 1 - al / A])
    return b / a[0], a / a[0]


def speaker(x: np.ndarray, fs: int, drive: float = 2.5, even: float = 0.08) -> np.ndarray:
    """Small Bluetooth speaker: 4th-order HP at 140 Hz, +4 dB bump at 220 Hz, soft clipping with a
    little asymmetry (even harmonics), LP at 15 kHz."""
    y = signal.sosfilt(signal.butter(4, 140, "high", fs=fs, output="sos"), x)
    b, a = _peaking(fs, 220, 4.0, 1.2)
    y = signal.lfilter(b, a, y)
    pk = np.max(np.abs(y)) + 1e-12
    u = y / pk
    y = (np.tanh(drive * u) / np.tanh(drive) + even * (u ** 2 - np.mean(u ** 2))) * pk
    return signal.sosfilt(signal.butter(4, 15000, "low", fs=fs, output="sos"), y)


def pink(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    # Voss-McCartney-like via filtering: 1/f approximation (Paul Kellet's coefficients)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    p = signal.lfilter(b, a, w)
    return p / (np.std(p) + 1e-20)


@dataclass
class Condition:
    name: str
    ser_db: float | None                # None = no bleed at all
    headphone: bool = False             # bleed through headphone leakage instead of a speaker
    vocal_rt60: float = 0.35
    vocal_drr_db: float = 9.0
    room_rt60: float = 0.45
    room_drr_db: float = -1.0
    base_delay_ms: float = 230.0
    drift_ppm: float = 60.0
    jump_ms: float = 15.0               # re-buffer step at 55 % of the clip
    noise_dbfs: float = -66.0           # room tone RMS
    self_noise_dbfs: float = -84.0
    vocal_rms_dbfs: float = -27.0       # over voice-active frames
    seed: int = 1


def active_mask(x: np.ndarray, fs: int, below_db: float = 35.0, frame_ms: float = 20.0) -> np.ndarray:
    n = int(fs * frame_ms / 1000)
    m = len(x) // n
    r = np.sqrt(np.mean(x[: m * n].reshape(m, n) ** 2, axis=1) + 1e-20)
    rdb = 20 * np.log10(r)
    act = rdb > (np.percentile(rdb, 95) - below_db)
    return np.repeat(act, n)[: len(x)] if m else np.zeros(len(x), bool)


def make(vocal: np.ndarray, beat: np.ndarray, fs: int, cond: Condition, beat_offset_s: float = 0.0) -> dict:
    """vocal: dry mono at fs; beat: (n, ch) at fs, the file as the app plays it.
    Returns dict with mix, target_dry, target_room, bleed, the true delay curve and the beat offset."""
    n = len(vocal)
    mask = active_mask(vocal, fs)
    v_room = signal.fftconvolve(vocal, rir(fs, cond.vocal_rt60, cond.vocal_drr_db, cond.seed * 101 + 1))[:n]
    t_dry = phone(vocal, fs)
    t_room = phone(v_room, fs)
    g_v = 10 ** (cond.vocal_rms_dbfs / 20) / (np.sqrt(np.mean(t_room[mask] ** 2)) + 1e-20)
    t_dry, t_room = t_dry * g_v, t_room * g_v
    x = beat.mean(axis=1) if beat.ndim == 2 else beat
    # timeline: take sample k hears beat sample k - D(k);  D = (beat placement) + latency + drift + step
    k = np.arange(n, dtype=np.float64)
    D = -beat_offset_s * fs + cond.base_delay_ms * 1e-3 * fs + cond.drift_ppm * 1e-6 * k
    D = D + np.where(k >= 0.55 * n, cond.jump_ms * 1e-3 * fs, 0.0)
    bleed = np.zeros(n)
    if cond.ser_db is not None:
        xd = align.render(x, D)
        if cond.headphone:
            # headphone leakage: thin (HP 400 Hz), no room, very quiet
            b0 = signal.sosfilt(signal.butter(2, 400, "high", fs=fs, output="sos"), xd)
        else:
            b0 = signal.fftconvolve(speaker(xd, fs), rir(fs, cond.room_rt60, cond.room_drr_db, cond.seed * 101 + 2))[:n]
        b0 = phone(b0, fs)
        p_v = np.mean(t_room[mask] ** 2)
        p_b = np.mean(b0[mask] ** 2) + 1e-20
        bleed = b0 * np.sqrt(p_v / p_b / 10 ** (cond.ser_db / 10))
    noise = pink(n, cond.seed * 101 + 3) * 10 ** (cond.noise_dbfs / 20)
    noise += np.random.default_rng(cond.seed * 101 + 4).standard_normal(n) * 10 ** (cond.self_noise_dbfs / 20)
    mix = t_room + bleed + noise
    return dict(mix=mix, target_dry=t_dry, target_room=t_room, bleed=bleed, noise=noise, delay=D,
                vocal_mask=mask, condition=asdict(cond))


def procedural_beat(seconds: float, fs: int = 48000, bpm: float = 90.0, seed: int = 7) -> np.ndarray:
    """A deterministic boom-bap style stereo beat made from scratch (kick, snare, hats, a sub-bass line), so the
    public benchmark needs no third-party music. Returns (n, 2) float64 peaking at -1 dBFS."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    out = np.zeros((n, 2))
    beat_s = 60.0 / bpm
    step = beat_s / 4                                     # 16th notes

    def place(sig: np.ndarray, t: float, pan: float = 0.0, gain: float = 1.0) -> None:
        i = int(round(t * fs))
        if i >= n:
            return
        m = min(len(sig), n - i)
        out[i:i + m, 0] += sig[:m] * gain * np.sqrt(0.5 * (1 - pan))
        out[i:i + m, 1] += sig[:m] * gain * np.sqrt(0.5 * (1 + pan))

    tk = np.arange(int(0.35 * fs)) / fs
    kick = np.sin(2 * np.pi * (45 * tk + 90 * 0.04 * (1 - np.exp(-tk / 0.04)))) * np.exp(-tk / 0.12)
    ts = np.arange(int(0.25 * fs)) / fs
    hp = signal.butter(2, 8000, "high", fs=fs, output="sos")
    bp = signal.butter(2, [1200, 6000], "band", fs=fs, output="sos")
    notes = [41.2, 41.2, 49.0, 36.7]                      # E1 E1 G1 D1, one per bar
    bars = int(np.ceil(seconds / (4 * beat_s)))
    for bar in range(bars):
        t0 = bar * 4 * beat_s
        for k in (0, 10):                                  # kick on 1 and the "and" of 3
            place(kick, t0 + k * step, gain=0.9)
        if rng.random() < 0.5:
            place(kick, t0 + 7 * step, gain=0.6)
        for k in (4, 12):                                  # snare on 2 and 4
            snare = (signal.sosfilt(bp, rng.standard_normal(len(ts))) * np.exp(-ts / 0.07)
                     + 0.4 * np.sin(2 * np.pi * 190 * ts) * np.exp(-ts / 0.05))
            place(snare, t0 + k * step + rng.normal(0, 0.004), pan=0.1, gain=0.7)
        for k in range(16):                                # hats, swung, varying velocity
            th = np.arange(int(0.05 * fs)) / fs
            hat = signal.sosfilt(hp, rng.standard_normal(len(th))) * np.exp(-th / 0.012)
            swing = 0.18 * step if k % 2 else 0.0
            place(hat, t0 + k * step + swing, pan=-0.3, gain=rng.uniform(0.15, 0.35))
        f = notes[bar % len(notes)]
        tb = np.arange(int(4 * beat_s * fs)) / fs
        bass = np.tanh(1.5 * np.sin(2 * np.pi * f * tb)) * np.minimum(1, tb / 0.01) * np.exp(-tb / 1.6)
        place(bass, t0, gain=0.45)
    return out * (10 ** (-1 / 20) / (np.max(np.abs(out)) + 1e-12))
