"""Measurement and scalar gain only: true peak (4x oversampled), BS.1770 loudness, EBU LRA, crest factor.

No dynamics processing anywhere: the only change to the audio is one gain factor.
"""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
from scipy import signal


def true_peak(x: np.ndarray, fs: int) -> float:
    """Linear true peak per ITU-R BS.1770-4 annex 2 (4x oversampling, 48-tap polyphase FIR)."""
    up = signal.resample_poly(np.asarray(x, dtype=np.float64), 4, 1, window=("kaiser", 8.0))
    return float(np.max(np.abs(up))) if len(up) else 0.0


def db(v: float) -> float:
    return float(20 * np.log10(max(v, 1e-12)))


def integrated_lufs(x: np.ndarray, fs: int) -> float:
    m = pyln.Meter(fs)                     # BS.1770-4, 400 ms blocks, -70/-10 gating
    return float(m.integrated_loudness(np.asarray(x, dtype=np.float64)))


def _k_weight(x, fs):
    m = pyln.Meter(fs)
    y = np.asarray(x, dtype=np.float64)
    for _, f in m._filters.items():          # pyloudnorm's K-weighting stages (high shelf + RLB high-pass)
        y = f.apply_filter(y)
    return y


def loudness_range(x: np.ndarray, fs: int) -> float:
    """EBU Tech 3342 LRA: short-term (3 s) loudness every 0.1 s, abs gate -70, rel gate -20 LU, P95 - P10."""
    k = _k_weight(x, fs)
    w, h = int(3 * fs), int(0.1 * fs)
    if len(k) < w:
        return float("nan")
    c = np.concatenate([[0.0], np.cumsum(k ** 2)])
    idx = np.arange(0, len(k) - w + 1, h)
    ms = (c[idx + w] - c[idx]) / w
    st = -0.691 + 10 * np.log10(ms + 1e-20)
    st = st[st > -70]
    if not len(st):
        return float("nan")
    rel = -0.691 + 10 * np.log10(np.mean(10 ** ((st + 0.691) / 10))) - 20
    st = st[st > rel]
    return float(np.percentile(st, 95) - np.percentile(st, 10))


def crest_db(x: np.ndarray) -> float:
    rms = np.sqrt(np.mean(np.asarray(x) ** 2))
    return db(float(np.max(np.abs(x)))) - db(float(rms))


def gain_to(x: np.ndarray, fs: int, mode: str = "match", reference: np.ndarray | None = None,
            ceiling_dbtp: float = -1.0, target_lufs: float = -18.0) -> tuple[float, dict]:
    """Scalar gain (linear). mode: 'match' (integrated loudness of ``reference``), 'lufs' (target_lufs),
    'peak' (true peak at the ceiling). The true peak never exceeds ``ceiling_dbtp``."""
    tp = true_peak(x, fs)
    lu = integrated_lufs(x, fs)
    if mode == "peak":
        g_db = ceiling_dbtp - db(tp)
    else:
        tgt = integrated_lufs(reference, fs) if mode == "match" else target_lufs
        g_db = tgt - lu
    g_db = min(g_db, ceiling_dbtp - db(tp))
    return float(10 ** (g_db / 20)), dict(gain_db=round(g_db, 3), in_true_peak_dbtp=round(db(tp), 3),
                                          in_lufs=round(lu, 3), out_true_peak_dbtp=round(db(tp) + g_db, 3))
