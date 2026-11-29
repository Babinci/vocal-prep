"""Objective metrics. Reference-based ones need the synthetic benchmark's truth; the rest work on real takes.

All functions return plain floats; nothing here renders audio or images.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from . import analysis, loudness


def si_sdr(est: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Scale-invariant SDR (dB), zero-mean, optionally over masked samples only."""
    if mask is not None:
        est, ref = est[mask], ref[mask]
    est = est - est.mean()
    ref = ref - ref.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-20)
    t = a * ref
    e = est - t
    return float(10 * np.log10((np.dot(t, t) + 1e-20) / (np.dot(e, e) + 1e-20)))


def lsd(est: np.ndarray, ref: np.ndarray, fs: int, fmax: float = 16000.0) -> float:
    """Log-spectral distance (dB) over frames where the reference is active (within 40 dB of its loud frames)."""
    f, _, E = signal.stft(est, fs, nperseg=2048, noverlap=1536)
    _, _, R = signal.stft(ref, fs, nperseg=2048, noverlap=1536)
    band = (f >= 50) & (f <= fmax)
    pe = np.log10(np.abs(E[band]) ** 2 + 1e-10)
    pr = np.log10(np.abs(R[band]) ** 2 + 1e-10)
    fr = 10 * np.log10(np.mean(np.abs(R[band]) ** 2, axis=0) + 1e-20)
    act = fr > np.percentile(fr, 95) - 40
    d = np.sqrt(np.mean((10 * (pe[:, act] - pr[:, act])) ** 2, axis=0))
    return float(np.mean(d))


def lag_ms(a: np.ndarray, b: np.ndarray, fs: int, max_ms: float = 20.0) -> float:
    """Lag of b relative to a in ms (GCC-PHAT, parabolic sub-sample peak)."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    R = np.conj(A) * B
    R /= np.abs(R) + 1e-12
    r = np.fft.irfft(R, n)
    m = int(max_ms * fs / 1000)
    r = np.concatenate([r[-m:], r[:m + 1]])
    k = int(np.argmax(r))
    d = 0.0
    if 0 < k < len(r) - 1:
        den = r[k - 1] - 2 * r[k] + r[k + 1]
        d = 0.5 * (r[k - 1] - r[k + 1]) / den if den != 0 else 0.0
    return float((k - m + d) / fs * 1000)


def coherent_part(out: np.ndarray, ref: np.ndarray, sel: np.ndarray, taps: int = 2048) -> np.ndarray:
    """Least-squares FIR estimate of the part of ``out`` that is linearly predictable from ``ref``
    (fitted on the samples in ``sel``), via the frequency-domain Wiener solution."""
    nfft = 8192
    f, Sxy = signal.csd(ref * sel, out * sel, nperseg=nfft)
    _, Sxx = signal.welch(ref * sel, nperseg=nfft)
    H = Sxy / (Sxx + 1e-20 * np.max(Sxx))
    h = np.fft.irfft(H, nfft)
    h = np.concatenate([h[-taps // 4:], h[: taps - taps // 4]])          # allow a little non-causality
    y = signal.fftconvolve(ref, h)[taps // 4: taps // 4 + len(ref)]
    return y


def bleed_metrics(inp: np.ndarray, out: np.ndarray, bleed: np.ndarray, vocal_mask: np.ndarray) -> dict:
    pause = (~vocal_mask) & (np.abs(bleed) > 0)
    # leave 0.25 s around voice activity out (reverb tails)
    k = int(0.25 * 48000)
    vm = ndimage.maximum_filter1d(vocal_mask.astype(np.uint8), 2 * k + 1, mode="constant") > 0  # O(n) dilation
    pause &= ~vm
    if pause.sum() < 48000:
        return dict(pause_seconds=round(pause.sum() / 48000, 2))
    e_in = np.mean(inp[pause] ** 2)
    e_out = np.mean(out[pause] ** 2)
    e_b = np.mean(bleed[pause] ** 2)
    cin = coherent_part(inp, bleed, pause)
    cout = coherent_part(out, bleed, pause)
    return dict(pause_seconds=round(pause.sum() / 48000, 2),
                pause_level_change_db=round(10 * np.log10(e_out / e_in), 2),
                beat_in_pause_in_db=round(10 * np.log10(np.mean(cin[pause] ** 2) / e_b + 1e-20), 2),
                beat_in_pause_out_db=round(10 * np.log10(np.mean(cout[pause] ** 2) / e_b + 1e-20), 2))


def take_deltas(inp: np.ndarray, out: np.ndarray, fs: int) -> dict:
    """Real-take metrics (no reference): what changed between the original and the processed take."""
    mi, mo = analysis.measure(inp, fs), analysis.measure(out, fs)
    vi = analysis.voiced_frames(inp, fs)
    li, lo = analysis.octave_ltas(inp, fs, vi), analysis.octave_ltas(out, fs, vi)
    off = mo["lufs"] - mi["lufs"]
    tilt = {k: round(lo[k] - li[k] - off, 2) for k in li if k in lo}
    core = [tilt[k] for k in tilt if 125 <= k <= 8000]
    return dict(
        floor_change_db=round(mo["floor_db"] - mi["floor_db"] - off, 2),
        voice_change_db=round(mo["voice_db"] - mi["voice_db"] - off, 2),
        snr_in_db=mi["snr_db"], snr_out_db=mo["snr_db"],
        decay_p10_in=mi["decay_rt60_p10"], decay_p10_out=mo["decay_rt60_p10"],
        decay_p25_in=mi["decay_rt60_p25"], decay_p25_out=mo["decay_rt60_p25"],
        crest_change_db=round(mo["crest_db"] - mi["crest_db"], 2),
        lra_change_lu=round(mo["lra"] - mi["lra"], 2),
        plosives_in=mi["plosives"], plosives_out=mo["plosives"],
        octave_change_db=tilt, max_abs_octave_change_125_8k_db=round(max(abs(v) for v in core), 2) if core else None,
        lag_ms=round(lag_ms(inp, out, fs), 4),
        true_peak_out_dbtp=mo["true_peak_dbtp"], lufs_out=mo["lufs"], lufs_in=mi["lufs"],
    )
