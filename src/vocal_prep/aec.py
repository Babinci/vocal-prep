"""Offline reference-based beat-bleed cancellation (linear, deterministic).

The beat is known exactly and has been resampled onto the take's timeline by
``align.render`` (drift and steps removed). What remains is the speaker + room
response, modelled per STFT band as a short convolution across frames
(convolutive transfer function, CTF):

    Y(k, m) = sum_r sum_{l=-pre}^{taps-1} H_r(k, l) X_r(k, m - l) + V(k, m)

H is estimated per block (default 8 s, 50 % overlap, Hann cross-fade of the
block outputs) by weighted least squares with Tikhonov regularisation. The
weights are iteratively re-weighted (IRLS): frames where the voice is loud get
less weight, so the voice does not bias the echo estimate ("double talk"). The
estimate is then subtracted. An optional, gentle residual-echo suppressor
(Wiener-like, floor limited) handles what the linear model cannot (speaker
non-linearity); it defaults to off because it can dull consonants.

All numpy float64; no randomness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass
class AecParams:
    n_fft: int = 2048
    hop: int = 512
    taps: int = 18             # causal frames (18 x 10.7 ms = 190 ms of echo tail)
    pre: int = 1               # non-causal frames (absorbs small alignment error)
    block_s: float = 8.0
    irls_iters: int = 2
    reg: float = 1e-3          # Tikhonov, relative to the mean reference power per band
    res_strength: float = 0.0  # residual echo suppression: 0 = off, 1 = full
    res_floor_db: float = -12.0
    fmax: float = 20000.0      # bands above are left untouched


def _stft(x, p):
    f, t, Z = signal.stft(x, nperseg=p.n_fft, noverlap=p.n_fft - p.hop, window="hann", boundary="even", padded=True)
    return Z


def _istft(Z, n, p):
    _, x = signal.istft(Z, nperseg=p.n_fft, noverlap=p.n_fft - p.hop, window="hann", boundary=True)
    out = np.zeros(n)
    m = min(n, len(x))
    out[:m] = x[:m]
    return out


def _lagged_block(Xs, kidx, s, e, taps, pre):
    """Regressors for bins kidx and frames s..e-1: (Kc, T, R*(taps+pre)), X_r[k, m - l], l = -pre..taps-1."""
    M = Xs[0].shape[1]
    T = e - s
    L = taps + pre
    out = np.zeros((len(kidx), T, len(Xs) * L), dtype=complex)
    for r, X in enumerate(Xs):
        for j, l in enumerate(range(-pre, taps)):
            a, b = s - l, e - l                     # source frames
            ca, cb = max(a, 0), min(b, M)
            if cb > ca:
                out[:, ca - a:cb - a, r * L + j] = X[kidx, ca:cb]
    return out


def _solve_block(P, Yb, p):
    """Weighted LS per bin with IRLS re-weighting. P: (Kc, T, RL), Yb: (Kc, T). Batched BLAS matmuls."""
    wt = np.ones(Yb.shape)
    H = None
    PH = np.conj(np.swapaxes(P, 1, 2))                         # (Kc, RL, T)
    eye = np.eye(P.shape[2])[None]
    for _ in range(max(p.irls_iters, 1)):
        PHw = PH * wt[:, None, :]
        A = PHw @ P                                            # (Kc, RL, RL)
        b = PHw @ Yb[:, :, None]                               # (Kc, RL, 1)
        tr = np.real(np.trace(A, axis1=1, axis2=2)) / A.shape[1]
        A = A + (p.reg * tr + 1e-18)[:, None, None] * eye
        H = np.linalg.solve(A, b)[:, :, 0]
        Eb = Yb - (P @ H[:, :, None])[:, :, 0]
        # weight ~ 1 / (residual power smoothed over 5 frames, floored at the band's median)
        sm = signal.convolve(np.abs(Eb) ** 2, np.ones((1, 5)) / 5, mode="same")
        med = np.median(sm, axis=1, keepdims=True) + 1e-20
        wt = 1.0 / np.maximum(sm, med)
        wt /= np.mean(wt, axis=1, keepdims=True)
    return H


def cancel(y: np.ndarray, refs: list[np.ndarray], fs: int, p: AecParams | None = None) -> tuple[np.ndarray, dict]:
    """Return (y with the linear bleed removed, diagnostics)."""
    p = p or AecParams()
    n = len(y)
    Y = _stft(y, p)
    K, M = Y.shape
    Xs = [_stft(r, p)[:, :M] for r in refs]
    freqs = np.arange(K) * fs / p.n_fft
    act = np.flatnonzero(freqs <= p.fmax)
    R = len(Xs)
    L = p.taps + p.pre
    blk = max(int(round(p.block_s * fs / p.hop)), 2 * L + 4)
    step = blk // 2
    starts = list(range(0, max(M - blk, 0) + 1, step))
    if starts[-1] + blk < M:
        starts.append(max(M - blk, 0))
    D = np.zeros_like(Y)          # echo estimate
    wsum = np.zeros(M)
    chunk = 96
    for s in starts:
        e = min(s + blk, M)
        w_t = np.hanning(e - s + 2)[1:-1]
        for c in range(0, len(act), chunk):
            kidx = act[c:c + chunk]
            P = _lagged_block(Xs, kidx, s, e, p.taps, p.pre)
            Yb = Y[kidx, s:e]
            H = _solve_block(P, Yb, p)
            D[kidx, s:e] += (P @ H[:, :, None])[:, :, 0] * w_t[None, :]
        wsum[s:e] += w_t
    D[:, wsum > 0] /= wsum[wsum > 0][None, :]
    E = Y - D
    diag = {}
    if p.res_strength > 0:
        # residual echo ~ beta(k) * |D|^2, beta from frames where the echo dominates the output
        pd = np.abs(D) ** 2
        pe = np.abs(E) ** 2
        ratio = pd / (pe + 1e-20)
        sel = ratio > np.percentile(ratio, 80, axis=1, keepdims=True)
        beta = np.array([np.median(pe[k, sel[k]] / (pd[k, sel[k]] + 1e-20)) if sel[k].any() else 0.0 for k in range(K)])
        beta = np.clip(beta, 0, 1)
        g = 1.0 - p.res_strength * beta[:, None] * pd / (pe + 1e-20)
        g = np.maximum(g, 10 ** (p.res_floor_db / 20))
        g = signal.convolve(g, np.ones((3, 3)) / 9, mode="same")   # smooth over time and frequency
        E = E * g
        diag["res_mean_gain_db"] = float(20 * np.log10(np.mean(g)))
    out = _istft(E, n, p)
    yd = _istft(D, n, p)
    diag.update(echo_est_to_input_db=float(10 * np.log10(np.sum(yd ** 2) / (np.sum(y ** 2) + 1e-20) + 1e-20)),
                output_to_input_db=float(10 * np.log10(np.sum(out ** 2) / (np.sum(y ** 2) + 1e-20) + 1e-20)),
                blocks=len(starts), refs=R)
    return out, diag
