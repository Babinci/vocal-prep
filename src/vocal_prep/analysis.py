"""Take measurements (no reference needed) and beat-bleed detection.

Everything here is numbers only: the pipeline never needs to look at or listen to the audio, and
neither does whoever reads its manifest.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from . import align, loudness


def frame_levels(y: np.ndarray, fs: int, frame_ms: float = 10.0, hp_hz: float = 80.0) -> np.ndarray:
    if hp_hz:
        y = signal.sosfiltfilt(signal.butter(2, hp_hz, "high", fs=fs, output="sos"), y)
    h = int(fs * frame_ms / 1000)
    m = len(y) // h
    return 10 * np.log10(np.mean(y[: m * h].reshape(m, h) ** 2, axis=1) + 1e-20)


def floor_voice(y: np.ndarray, fs: int) -> tuple[float, float]:
    """(pause floor = 10th percentile, voice = 95th percentile) of 10 ms frame levels, dBFS, 80 Hz HP."""
    lv = frame_levels(y, fs)
    return float(np.percentile(lv, 10)), float(np.percentile(lv, 95))


def voice_decays(y: np.ndarray, fs: int, band=(1000, 4000), hop_ms: float = 2.0) -> np.ndarray:
    """RT60-equivalent of every free 15 dB voice decay within 250 ms (the room bounds the fastest ones)."""
    sos = signal.butter(4, band, btype="band", fs=fs, output="sos")
    yb = signal.sosfiltfilt(sos, y)
    h = int(fs * hop_ms / 1000)
    m = len(yb) // h
    if m < 10:
        return np.array([])
    e = np.mean(yb[: m * h].reshape(m, h) ** 2, axis=1)
    e = np.convolve(e, np.ones(3) / 3, mode="same")
    edb = 10 * np.log10(e + 1e-14)
    floor = np.percentile(edb, 5)
    out = []
    span = int(250 / hop_ms)
    i = 1
    while i < m - span:
        if edb[i] >= edb[i - 1] and edb[i] >= edb[i + 1] and edb[i] > floor + 25:
            seg = edb[i:i + span]
            k = np.flatnonzero(seg <= seg[0] - 15)
            if len(k) and np.all(np.diff(seg[: k[0] + 1]) <= 1.0):
                kk = k[0]
                t = np.arange(kk + 1) * hop_ms / 1000
                slope = np.polyfit(t, seg[: kk + 1], 1)[0]
                if slope < 0:
                    out.append(-60 / slope)
                i += kk
                continue
        i += 1
    return np.array(out)


def plosive_events(y: np.ndarray, fs: int, rise_db: float = 9.0, dominance_db: float = 3.0) -> int:
    hop, win = int(fs * 0.0025), int(fs * 0.02)

    def band(lo, hi):
        sos = signal.butter(4, [lo, hi] if lo > 0 else hi, btype="band" if lo > 0 else "low", fs=fs, output="sos")
        b = signal.sosfiltfilt(sos, y)
        n = (len(y) - win) // hop + 1
        idx = np.arange(win)[None, :] + hop * np.arange(max(n, 0))[:, None]
        return 10 * np.log10(np.mean(b[idx] ** 2, axis=1) + 1e-20)

    lf, mid = band(20, 120), band(300, 3000)
    med = signal.medfilt(lf, kernel_size=201)
    hit = (lf - med >= rise_db) & (lf - mid >= dominance_db)
    return int(np.sum(np.diff(np.concatenate([[0], hit.astype(int)])) == 1))


def octave_ltas(y: np.ndarray, fs: int, voiced: np.ndarray | None = None) -> dict:
    """Mean level per octave band (63 Hz .. 16 kHz) over voiced 10 ms frames, dB."""
    f, t, Z = signal.stft(y, fs, nperseg=4096, noverlap=3072)
    P = np.abs(Z) ** 2
    if voiced is not None:
        P = P[:, voiced[: P.shape[1]]] if voiced[: P.shape[1]].any() else P
    out = {}
    for fc in (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000):
        sel = (f >= fc / np.sqrt(2)) & (f < fc * np.sqrt(2))
        if sel.any() and fc * np.sqrt(2) < fs / 2:
            out[fc] = float(10 * np.log10(np.mean(P[sel]) + 1e-30))
    return out


def voiced_frames(y: np.ndarray, fs: int, nperseg=4096, hop=1024, below_db=20.0) -> np.ndarray:
    m = (len(y) - nperseg) // hop + 1
    if m <= 0:
        return np.ones(1, bool)
    idx = np.arange(nperseg)[None, :] + hop * np.arange(m)[:, None]
    lv = 10 * np.log10(np.mean(y[idx] ** 2, axis=1) + 1e-20)
    v = lv > np.percentile(lv, 95) - below_db
    return np.concatenate([np.zeros(2, bool), v, np.zeros(4, bool)])      # stft has boundary frames


def measure(y: np.ndarray, fs: int) -> dict:
    fl, vo = floor_voice(y, fs)
    d = voice_decays(y, fs)
    return dict(
        floor_db=round(fl, 2), voice_db=round(vo, 2), snr_db=round(vo - fl, 2),
        decay_n=int(len(d)),
        decay_rt60_p10=round(float(np.percentile(d, 10)), 4) if len(d) >= 8 else None,
        decay_rt60_p25=round(float(np.percentile(d, 25)), 4) if len(d) >= 8 else None,
        plosives=plosive_events(y, fs),
        lufs=round(loudness.integrated_lufs(y, fs), 2),
        lra=round(loudness.loudness_range(y, fs), 2),
        crest_db=round(loudness.crest_db(y), 2),
        true_peak_dbtp=round(loudness.db(loudness.true_peak(y, fs)), 2),
        seconds=round(len(y) / fs, 3),
    )


# ---------------------------------------------------------------- bleed

def detect_bleed(y: np.ndarray, beat: np.ndarray, fs: int, priors_s: list[float], cfg: dict) -> tuple[dict, list]:
    """Find the beat inside the take. Returns (result, references aligned to the take timeline).

    beat: (n, ch) as the app played it. The references are mid (and side for stereo beats) rendered
    with the fitted delay curve, i.e. ref[n] = beat(n - D(n)), so the AEC only has to model the
    speaker + room response, not the timing.
    """
    b = cfg.get("bleed", {})
    mono = beat.mean(axis=1) if beat.ndim == 2 else beat
    prior = priors_s[0] * fs if priors_s else None
    co = align.coarse_offset(y, mono, fs, prior=prior)
    tr = align.track(y, mono, fs, co.lag)
    cv = align.fit_curve(tr, len(y) / fs, fs, pnr_min=b.get("pnr_min", 6.0))
    if cv.detectable and b.get("refine_steps", True):
        cv = align.refine_curve(y, mono, fs, tr, cv, pnr_min=b.get("pnr_min", 6.0))
    used, total = cv.used, cv.total
    detectable = bool(cv.detectable and used >= b.get("min_windows", 6) and used >= b.get("min_fraction", 0.25) * total)
    res = dict(detectable=detectable, coarse_lag_s=round(co.lag / fs, 6), coarse_pnr=round(co.pnr, 2),
               used_prior=co.used_prior, prior_s=priors_s[:3], windows_used=used, windows_total=total,
               window_pnr_median=round(float(np.median(tr.pnr)), 2) if len(tr.pnr) else None,
               window_pnr_p90=round(float(np.percentile(tr.pnr, 90)), 2) if len(tr.pnr) else None,
               curve=cv.to_json())
    refs = []
    if detectable:
        delay = cv.at(np.arange(len(y)), fs)
        chans = [mono] + ([0.5 * (beat[:, 0] - beat[:, 1])] if beat.ndim == 2 and beat.shape[1] >= 2 else [])
        for c in chans:
            r = align.render(c, delay)
            if np.sum(r ** 2) > 1e-12:
                refs.append(r)
        res["refs"] = len(refs)
    return res, refs
