"""Classic, deterministic vocal clean-up: subsonic high-pass, de-plosive, optional gentle de-esser.

All filters are zero-phase (forward-backward), so nothing moves in time and the
original and processed signals stay sample-aligned (they cross-fade without
comb filtering).

De-plosive: a plosive (p, b, t, d, k close to a phone mic) is a burst of
low-frequency pressure at an onset. Detection per 2.5 ms hop:
  LF  = energy 20-120 Hz,  MID = energy 300-3000 Hz (20 ms windows)
  event if LF rises >= rise_db above its running median over 0.5 s
        and LF exceeds MID by >= dominance_db
The gain envelope (attack 3 ms before, hold 30 ms, release 60 ms) cross-fades the
signal towards a high-passed copy (2nd-order Butterworth at cutoff_hz, zero phase),
so only the bursts lose their low end; vowels and the rest keep theirs.

De-esser (off by default): split-band, the 5-12 kHz band is reduced by at most
max_reduction_db where its short-term energy exceeds the signal's own median
sibilance level by more than threshold_db. Polish relies on sz/cz/s/c; keep it light.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


def _zp_sos(kind: str, fc, fs: int, order: int = 2):
    return signal.butter(order, fc, btype=kind, fs=fs, output="sos")


def highpass(x: np.ndarray, fs: int, cutoff_hz: float = 50.0, order: int = 2) -> np.ndarray:
    if cutoff_hz <= 0:
        return x
    return signal.sosfiltfilt(_zp_sos("highpass", cutoff_hz, fs, order), x)


def _band_energy(x, fs, lo, hi, win, hop):
    sos = signal.butter(4, [lo, hi] if lo > 0 else hi, btype="band" if lo > 0 else "low", fs=fs, output="sos")
    b = signal.sosfiltfilt(sos, x)
    n = (len(x) - win) // hop + 1
    idx = np.arange(win)[None, :] + hop * np.arange(max(n, 0))[:, None]
    return np.mean(b[idx] ** 2, axis=1) + 1e-20


@dataclass
class DeplosiveParams:
    cutoff_hz: float = 160.0
    rise_db: float = 9.0
    dominance_db: float = 3.0
    attack_ms: float = 3.0
    hold_ms: float = 30.0
    release_ms: float = 60.0
    max_depth: float = 1.0        # 1 = full high-pass during the burst


def deplosive(x: np.ndarray, fs: int, p: DeplosiveParams | None = None) -> tuple[np.ndarray, dict]:
    p = p or DeplosiveParams()
    hop = int(fs * 0.0025)
    win = int(fs * 0.02)
    lf = 10 * np.log10(_band_energy(x, fs, 20, 120, win, hop))
    mid = 10 * np.log10(_band_energy(x, fs, 300, 3000, win, hop))
    med = signal.medfilt(lf, kernel_size=2 * int(0.25 / 0.0025) + 1)
    hit = (lf - med >= p.rise_db) & (lf - mid >= p.dominance_db)
    # events: rising edges
    edges = np.flatnonzero(np.diff(np.concatenate([[0], hit.astype(int)])) == 1)
    g = np.zeros(len(x))
    a = int(p.attack_ms * fs / 1000)
    h = int(p.hold_ms * fs / 1000)
    r = int(p.release_ms * fs / 1000)
    shape = np.concatenate([np.linspace(0, 1, a, endpoint=False), np.ones(h), np.linspace(1, 0, r)])
    for e in edges:
        s0 = e * hop + win // 2 - a
        lo, hi = max(s0, 0), min(s0 + len(shape), len(x))
        if hi > lo:
            g[lo:hi] = np.maximum(g[lo:hi], shape[lo - s0:hi - s0])
    g *= p.max_depth
    hp = signal.sosfiltfilt(_zp_sos("highpass", p.cutoff_hz, fs, 2), x)
    y = x + g * (hp - x)
    return y, dict(events=int(len(edges)), per_minute=round(len(edges) / (len(x) / fs / 60), 1),
                   lf_removed_db=float(10 * np.log10(np.sum((x - y) ** 2) / (np.sum(x ** 2) + 1e-20) + 1e-20)))


@dataclass
class DeessParams:
    band_hz: tuple = (5000.0, 12000.0)
    threshold_db: float = 8.0
    max_reduction_db: float = 3.0
    window_ms: float = 10.0


def deess(x: np.ndarray, fs: int, p: DeessParams | None = None) -> tuple[np.ndarray, dict]:
    p = p or DeessParams()
    sos = signal.butter(4, list(p.band_hz), btype="band", fs=fs, output="sos")
    band = signal.sosfiltfilt(sos, x)
    w = int(fs * p.window_ms / 1000)
    env = np.sqrt(signal.fftconvolve(band ** 2, np.ones(w) / w, mode="same").clip(min=0) + 1e-20)
    edb = 20 * np.log10(env)
    active = edb > np.percentile(edb, 50)
    ref = np.median(edb[active]) if active.any() else np.median(edb)
    over = np.clip(edb - (ref + p.threshold_db), 0, None)
    red_db = np.minimum(over * 0.5, p.max_reduction_db)
    sm = signal.windows.hann(int(fs * 0.01))
    red_db = signal.fftconvolve(red_db, sm / sm.sum(), mode="same")
    gain = 10 ** (-red_db / 20)
    y = x - band + band * gain
    return y, dict(max_reduction_db=float(red_db.max()), mean_reduction_db=float(red_db.mean()))
