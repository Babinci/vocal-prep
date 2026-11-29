"""Find the known beat inside a vocal recording and follow its delay to a fraction of a sample.

Signal model (as in rec_booth docs/bluetooth-recording.md):

    y[n] = (h * x)(n - D(n)) + v[n] + w[n]

x is the beat as sent, y the microphone, h speaker + room, v the voice, w noise.
D(n) (in samples) is the Bluetooth/output delay: slowly varying (clock drift)
with occasional steps (A2DP re-buffering). rec_booth's own map has 5 ms steps;
cancelling the bleed needs much more, so this module re-measures it:

1. ``coarse_offset``  whitened (PHAT) cross-correlation of the whole take against
   the whole beat at 8 kHz, every lag; the project's placement is only a prior.
2. ``track``          Welch-averaged GCC-PHAT at the full rate in long windows
   around the coarse offset; 1/16-sample peak; confidence = peak-to-noise ratio.
3. ``fit_curve``      steps + one shared clock-drift slope through the confident windows;
   ``refine_curve``   step times re-located with short-frame PHAT, slope refitted from pure windows
   (linear = constant clock drift; a persistent change = a step).
4. ``render``         the beat resampled onto the take's timeline,
   x_al[n] = x(n - D(n)), 32-tap Kaiser-windowed sinc.

Everything is plain float64 numpy/scipy: deterministic and device-independent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import soxr
from scipy import fft as sfft
from scipy import signal, special


# ---------------------------------------------------------------- coarse


@dataclass
class Coarse:
    lag: float               # samples at the full rate: y[n] ~ x[n - lag]
    pnr: float               # peak / rms of the correlation over all lags
    candidates: list = field(default_factory=list)   # (lag_samples, rel_height)
    used_prior: bool = False


def _phat_xcorr(y: np.ndarray, x: np.ndarray, fs: int, band: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Full-length GCC-PHAT. Returns (lags, r) with r[k] for y[n] ~ x[n - lags[k]]."""
    n = sfft.next_fast_len(len(y) + len(x))
    Y = sfft.rfft(y, n)
    X = sfft.rfft(x, n)
    G = Y * np.conj(X)
    G /= np.abs(G) + 1e-12
    f = np.fft.rfftfreq(n, 1.0 / fs)
    G[(f < band[0]) | (f > band[1])] = 0.0
    r = sfft.irfft(G, n)
    lags = np.concatenate([np.arange(-(len(x) - 1), 0), np.arange(0, len(y))])
    vals = np.concatenate([r[n - (len(x) - 1):], r[:len(y)]])
    return lags, vals


def coarse_offset(y: np.ndarray, x: np.ndarray, fs: int, prior: float | None = None,
                  prior_window_s: float = 0.4, prior_min_rel: float = 0.6,
                  band: tuple[float, float] = (120.0, 3600.0), fs_c: int = 8000) -> Coarse:
    yc = soxr.resample(y, fs, fs_c, quality="HQ")
    xc = soxr.resample(x, fs, fs_c, quality="HQ")
    lags, r = _phat_xcorr(yc, xc, fs_c, band)
    a = np.abs(r)
    rms = float(np.sqrt(np.mean(a ** 2))) + 1e-20
    # local maxima, best first
    peaks, _ = signal.find_peaks(a, distance=int(0.05 * fs_c))
    order = peaks[np.argsort(a[peaks])[::-1]][:12]
    top = a[order[0]]
    cands = [(float(lags[i]) * fs / fs_c, float(a[i] / top)) for i in order]
    best = order[0]
    used_prior = False
    if prior is not None:
        near = [i for i in order if abs(lags[i] * fs / fs_c - prior) <= prior_window_s * fs]
        if near and a[near[0]] >= prior_min_rel * top and near[0] != best:
            best = near[0]
            used_prior = True
    # parabolic refinement at the coarse rate
    i = best
    lag_c = float(lags[i])
    if 0 < i < len(a) - 1:
        y0, y1, y2 = a[i - 1], a[i], a[i + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            lag_c += 0.5 * (y0 - y2) / den
    return Coarse(lag=lag_c * fs / fs_c, pnr=float(a[best] / rms), candidates=cands, used_prior=used_prior)


# ---------------------------------------------------------------- fine tracking


@dataclass
class Track:
    t: np.ndarray        # window centres, s
    delay: np.ndarray    # samples (absolute: y[n] ~ x[n - delay])
    pnr: np.ndarray      # peak / rms of the correlation in the search range
    msc: np.ndarray      # mean magnitude-squared coherence in band (0..1)
    lag0: float
    params: dict


def _frames(sig: np.ndarray, starts: np.ndarray, frame: int, win: np.ndarray) -> np.ndarray:
    out = np.zeros((len(starts), frame), dtype=np.float64)
    n = len(sig)
    for k, s in enumerate(starts):
        a, b = max(s, 0), min(s + frame, n)
        if b > a:
            out[k, a - s:b - s] = sig[a:b]
    return out * win


def track(y: np.ndarray, x: np.ndarray, fs: int, lag0: float, win_s: float = 6.0, hop_s: float = 1.0,
          frame: int = 8192, search_ms: float = 40.0, band: tuple[float, float] = (150.0, 7000.0),
          oversample: int = 16) -> Track:
    """Delay per window, relative to lag0, refined to 1/oversample sample."""
    hopf = frame // 2
    win = signal.get_window("hann", frame, fftbins=True)
    l0 = int(np.floor(lag0))
    frac = lag0 - l0
    starts = np.arange(0, max(len(y) - frame, 0) + 1, hopf)
    Yf = sfft.rfft(_frames(y, starts, frame, win), axis=1)
    Xf = sfft.rfft(_frames(x, starts - l0, frame, win), axis=1)
    f = np.fft.rfftfreq(frame, 1.0 / fs)
    Xf *= np.exp(-2j * np.pi * f * frac / fs)[None, :]        # fractional part of lag0
    mask = (f >= band[0]) & (f <= band[1])
    nwin = max(int(round(win_s * fs / hopf)), 1)
    step = max(int(round(hop_s * fs / hopf)), 1)
    search = int(round(search_ms * 1e-3 * fs * oversample))
    t_out, d_out, p_out, c_out = [], [], [], []
    nfft = frame * oversample
    for a in range(0, max(len(starts) - nwin, 0) + 1, step):
        b = a + nwin
        Sxy = np.sum(Yf[a:b] * np.conj(Xf[a:b]), axis=0)
        Sxx = np.sum(np.abs(Xf[a:b]) ** 2, axis=0)
        Syy = np.sum(np.abs(Yf[a:b]) ** 2, axis=0)
        if Sxx[mask].sum() <= 1e-18:          # beat silent here
            continue
        G = Sxy / (np.abs(Sxy) + 1e-20)
        G[~mask] = 0.0
        r = sfft.irfft(G, nfft)
        r = np.concatenate([r[-search:], r[:search + 1]])     # lags -search..+search (oversampled)
        ar = np.abs(r)
        i = int(np.argmax(ar))
        d = float(i - search)
        if 0 < i < len(ar) - 1:
            y0, y1, y2 = ar[i - 1], ar[i], ar[i + 1]
            den = y0 - 2 * y1 + y2
            if den != 0:
                d += 0.5 * (y0 - y2) / den
        pnr = float(ar[i] / (np.sqrt(np.mean(ar ** 2)) + 1e-20))
        msc = float(np.mean((np.abs(Sxy[mask]) ** 2) / (Sxx[mask] * Syy[mask] + 1e-30)))
        centre = (starts[a] + starts[b - 1] + frame) / 2.0 / fs
        t_out.append(centre)
        d_out.append(lag0 + d / oversample)
        p_out.append(pnr)
        c_out.append(msc)
    return Track(t=np.array(t_out), delay=np.array(d_out), pnr=np.array(p_out), msc=np.array(c_out), lag0=lag0,
                 params=dict(win_s=win_s, hop_s=hop_s, frame=frame, search_ms=search_ms, band=list(band),
                             oversample=oversample))


# ---------------------------------------------------------------- curve


@dataclass
class Curve:
    knots_t: np.ndarray          # s, segment boundaries [t0, t1, ..., tK] (t0 = 0, tK = duration)
    seg_a: np.ndarray            # per segment: delay = a + b * t   (samples, t in s)
    seg_b: np.ndarray
    detectable: bool
    residual_std: float          # samples, confident windows vs. the fit
    used: int                    # confident windows used
    total: int
    steps: list                  # (time_s, size_samples)
    drift_ppm: float             # weighted mean slope
    info: dict = field(default_factory=dict)   # diagnostics (window bounds per step, refinement, model)

    def at(self, n: np.ndarray, fs: int) -> np.ndarray:
        t = np.asarray(n, dtype=np.float64) / fs
        k = np.clip(np.searchsorted(self.knots_t, t, side="right") - 1, 0, len(self.seg_a) - 1)
        return self.seg_a[k] + self.seg_b[k] * t

    def to_json(self) -> dict:
        return dict(detectable=self.detectable, knots_t=[round(float(v), 4) for v in self.knots_t],
                    seg_a=[float(v) for v in self.seg_a], seg_b=[float(v) for v in self.seg_b],
                    residual_std_samples=self.residual_std, used=self.used, total=self.total,
                    steps=[(round(float(a), 3), round(float(b), 3)) for a, b in self.steps], drift_ppm=self.drift_ppm,
                    info=self.info)


def _confident(tr: Track, fs: int, pnr_min: float, step_ms: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Confident windows (PNR >= pnr_min), minus repetition aliases far from a running median."""
    ok = tr.pnr >= pnr_min
    t, d, w = tr.t[ok], tr.delay[ok], tr.pnr[ok] ** 2
    if len(t) < 3:
        return t, d, w
    med = signal.medfilt(d, kernel_size=5) if len(d) >= 5 else np.full_like(d, np.median(d))
    keep = np.abs(d - med) <= max(4 * step_ms * 1e-3 * fs, 8.0)
    return t[keep], d[keep], w[keep]


def _joint_huber(t: np.ndarray, d: np.ndarray, w: np.ndarray, seg: np.ndarray, nseg: int, shared: bool = True,
                 iters: int = 20, k: float = 1.345) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Huber IRLS of  d = a[seg] + b * t  (one clock-drift slope for the whole take, an offset per segment)
    or, with shared=False, of  d = a[seg] + b[seg] * t.  Segments without windows get NaN."""
    present = np.unique(seg)
    col = {int(s): j for j, s in enumerate(present)}
    m = len(present)
    idx = np.array([col[int(s)] for s in seg], dtype=np.int64)
    rows = np.arange(len(t))
    A = np.zeros((len(t), m + (1 if shared else m)))
    A[rows, idx] = 1.0
    if shared:
        A[:, m] = t
    else:
        A[rows, m + idx] = t
    ww = w.astype(np.float64).copy()
    coef = np.zeros(A.shape[1])
    for _ in range(iters):
        W = np.sqrt(ww)[:, None]
        coef, *_ = np.linalg.lstsq(A * W, d * W[:, 0], rcond=None)
        res = d - A @ coef
        s = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-9
        u = np.abs(res) / (k * s)
        ww = w * np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
    a = np.full(nseg, np.nan)
    b = np.full(nseg, np.nan)
    for s, j in col.items():
        a[s] = coef[j]
        b[s] = coef[m] if shared else coef[m + j]
    return a, b, d - A @ coef


def _steps_and_drift(knots: np.ndarray, a: np.ndarray, b: np.ndarray, fs: int) -> tuple[list, float]:
    steps = [(float(knots[i]), float((a[i] + b[i] * knots[i]) - (a[i - 1] + b[i - 1] * knots[i])))
             for i in range(1, len(knots) - 1)]
    lens = np.diff(knots)
    return steps, float(np.sum(b * lens) / np.sum(lens) / fs * 1e6)


def fit_curve(tr: Track, duration_s: float, fs: int, pnr_min: float = 6.0, step_ms: float = 0.6,
              min_seg_windows: int = 3) -> Curve:
    """Steps (persistent jumps of the drift-corrected delay) plus ONE clock-drift slope shared by all
    segments, fitted jointly (Huber). Step times are only window-accurate here; see ``refine_curve``.

    Physical model: the speaker's DAC clock runs at a constant ratio to the phone's ADC clock (one slope);
    the Bluetooth stack occasionally drops or repeats audio to re-centre its buffer (a step). Comparing each
    new window with the *recent* level of the drift-corrected delay keeps drift from looking like a step.
    """
    t, d, w = _confident(tr, fs, pnr_min, step_ms)
    if len(t) < 3:
        return Curve(np.array([0.0, duration_s]), np.array([tr.lag0]), np.array([0.0]), False, float("nan"),
                     int(len(t)), int(len(tr.t)), [], 0.0)
    dt = np.diff(t)
    okd = dt > 0
    b0 = float(np.median(np.diff(d)[okd] / dt[okd])) if np.any(okd) else 0.0
    r = d - b0 * t                                   # drift-corrected
    thr = step_ms * 1e-3 * fs
    bounds = [0]
    i = min_seg_windows
    while i <= len(r) - min_seg_windows:
        left = np.median(r[max(bounds[-1], i - 2 * min_seg_windows):i])
        right = np.median(r[i:i + min_seg_windows])
        if abs(right - left) > thr and np.all(np.abs(r[i:i + min_seg_windows] - right) < thr / 2):
            bounds.append(i)
            i += min_seg_windows
        else:
            i += 1
    bounds.append(len(r))
    nseg = len(bounds) - 1
    seg = np.zeros(len(t), dtype=np.int64)
    knots = [0.0]
    edges = []
    for k, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        seg[s:e] = k
        if s > 0:
            knots.append(0.5 * (t[s - 1] + t[s]))
            edges.append((float(t[s - 1]), float(t[s])))
    knots.append(duration_s)
    knots = np.array(knots)
    a, b, res = _joint_huber(t, d, w, seg, nseg, shared=True)
    steps, drift_ppm = _steps_and_drift(knots, a, b, fs)
    return Curve(knots, a, b, True, float(np.sqrt(np.mean(res ** 2))), int(len(t)), int(len(tr.t)), steps, drift_ppm,
                 info=dict(model="shared-slope", stage="window", step_window_edges=edges,
                           seg_windows=[int(np.sum(seg == k)) for k in range(nseg)]))


def refine_curve(y: np.ndarray, x: np.ndarray, fs: int, tr: Track, cv: Curve, pnr_min: float = 6.0,
                 step_ms: float = 0.6, frame_s: float = 0.4, hop_s: float = 0.05, tol_ms: float = 1.0,
                 band: tuple[float, float] = (150.0, 7000.0), margin_s: float = 0.5, de_drift_passes: int = 2,
                 residual_search_ms: float = 3.0, search_max_s: float = 30.0) -> Curve:
    """1) Re-locate every step to ~hop_s: in short frames the whitened (PHAT) cross-correlation of the take
    with the beat rendered at the delay *before* the step is read at the lag of each hypothesis (0 and the
    step size); the switch time maximising  sum(peak_A before) + sum(peak_B after)  is the step.
    2) Refit offsets + the shared slope from the windows that lie wholly inside one segment (a window that
    straddles a step measures a delay that belongs to neither side's centre time).
    3) Keep per-segment slopes only if they cut the residual by > 30 % with >= 6 pure windows per segment.
    """
    if not cv.detectable:
        return cv
    p = tr.params
    hopf = p["frame"] // 2
    nwin = max(int(round(p["win_s"] * fs / hopf)), 1)
    ext = ((nwin - 1) * hopf + p["frame"]) / fs      # seconds covered by one tracking window
    knots = np.array(cv.knots_t, dtype=np.float64)
    a0, b0 = np.array(cv.seg_a, dtype=np.float64), np.array(cv.seg_b, dtype=np.float64)
    fl, hp = int(round(frame_s * fs)), int(round(hop_s * fs))
    win = signal.get_window("hann", fl, fftbins=True)
    f = np.fft.rfftfreq(fl, 1.0 / fs)
    mask = (f >= band[0]) & (f <= band[1])
    tol = tol_ms * 1e-3 * fs
    edges = cv.info.get("step_window_edges", [])
    ref_info = []
    for i in range(1, len(knots) - 1):
        # The whole span between the neighbouring steps (bounded): windows that straddle a step can report
        # either side's delay, so the window-stage position can be several seconds off (seen: 5 s at SER 0 dB).
        lo = max(knots[i - 1] + margin_s, knots[i] - search_max_s)
        hi = min(knots[i + 1] - margin_s, knots[i] + search_max_s)
        n0, n1 = int(lo * fs), int(hi * fs)
        if n1 - n0 < 3 * fl:
            ref_info.append(dict(old_s=round(float(knots[i]), 3), skipped="interval too short"))
            continue
        tt = np.arange(n0, n1) / fs
        dA = a0[i - 1] + b0[i - 1] * tt
        dB = a0[i] + b0[i] * tt
        ys = y[n0:n1]
        xa = render(x, dA - n0)
        starts = np.arange(0, len(ys) - fl + 1, hp)
        sA = np.zeros(len(starts))
        sB = np.zeros(len(starts))
        for j, s in enumerate(starts):
            S = sfft.rfft(ys[s:s + fl] * win) * np.conj(sfft.rfft(xa[s:s + fl] * win))
            G = S / (np.abs(S) + 1e-20)
            G[~mask] = 0.0
            rr = np.abs(sfft.irfft(G, fl))
            lagB = float(dB[s + fl // 2] - dA[s + fl // 2])
            for arr, c in ((sA, 0.0), (sB, lagB)):
                ix = np.arange(int(np.floor(c - tol)), int(np.ceil(c + tol)) + 1) % fl
                arr[j] = float(np.max(rr[ix]))
        score = np.concatenate([[0.0], np.cumsum(sA - sB)])
        kk = int(np.argmax(score))
        centres = (starts + fl / 2) / fs + lo
        if 0 < kk < len(starts):
            new_t = 0.5 * (centres[kk - 1] + centres[kk])
            conf = float(score[kk] - max(score[0], score[-1]))
        else:
            new_t, conf = float(knots[i]), 0.0          # no switch inside the interval: keep the window estimate
        ref_info.append(dict(old_s=round(float(knots[i]), 3), new_s=round(float(new_t), 3),
                             search_s=[round(lo, 2), round(hi, 2)], confidence=round(conf, 3),
                             frames=int(len(starts))))
        knots[i] = new_t
    # refit from pure windows
    t, d, w = _confident(tr, fs, pnr_min, step_ms)
    nseg = len(knots) - 1
    seg = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, nseg - 1)
    inner = knots[1:-1]
    pure = np.ones(len(t), dtype=bool)
    for kn in inner:
        pure &= ~((t - ext / 2 < kn) & (t + ext / 2 > kn))
    use = pure.copy()
    for k in range(nseg):
        if np.sum(pure & (seg == k)) < 2:
            use |= seg == k                             # short segment: fall back to its straddling windows
    a, b, res = _joint_huber(t[use], d[use], w[use], seg[use], nseg, shared=True)
    model = "shared-slope"
    rms = float(np.sqrt(np.mean(res ** 2))) if len(res) else float("nan")
    if nseg > 1 and all(np.sum(pure & (seg == k)) >= 6 for k in range(nseg)):
        a2, b2, res2 = _joint_huber(t[pure], d[pure], w[pure], seg[pure], nseg, shared=False)
        rms2 = float(np.sqrt(np.mean(res2 ** 2)))
        if rms2 < 0.7 * rms:
            a, b, res, rms, model = a2, b2, res2, rms2, "per-segment-slope"
    for k in range(nseg):                              # a segment without any window keeps its window-stage fit
        if not np.isfinite(a[k]):
            a[k], b[k] = a0[min(k, len(a0) - 1)], b0[min(k, len(b0) - 1)]
    cur = Curve(knots, a, b, True, rms, cv.used, cv.total, [], 0.0)
    # 4) de-drift passes: inside a 6 s window the delay moves by drift * 6 s (17 samples at 60 ppm), which
    #    smears the PHAT peak toward wherever the beat is loudest. Rendering the beat with the current curve
    #    first leaves only the (small, near-constant) residual delay to measure.
    passes = []
    for _ in range(de_drift_passes):
        xr = render(x, cur.at(np.arange(len(y)), fs))
        tr2 = track(y, xr, fs, 0.0, win_s=p["win_s"], hop_s=p["hop_s"], frame=p["frame"], search_ms=residual_search_ms,
                    band=tuple(p["band"]), oversample=p["oversample"])
        if len(tr2.t) == 0:
            break
        tr_abs = Track(t=tr2.t, delay=cur.at(tr2.t * fs, fs) + tr2.delay, pnr=tr2.pnr, msc=tr2.msc, lag0=0.0,
                       params=tr2.params)
        t2, d2, w2 = _confident(tr_abs, fs, pnr_min, step_ms)
        if len(t2) < 3:
            break
        seg2 = np.clip(np.searchsorted(knots, t2, side="right") - 1, 0, nseg - 1)
        sh = model == "shared-slope"
        a2, b2, res2 = _joint_huber(t2, d2, w2, seg2, nseg, shared=sh)
        for k in range(nseg):
            if not np.isfinite(a2[k]):
                a2[k], b2[k] = cur.seg_a[k], cur.seg_b[k]
        rms = float(np.sqrt(np.mean(res2 ** 2)))
        resid = tr2.delay[tr2.pnr >= pnr_min]
        passes.append(dict(windows=int(len(t2)), residual_rms=round(rms, 3),
                           residual_median=round(float(np.median(resid)), 3) if len(resid) else None))
        cur = Curve(knots, a2, b2, True, rms, cv.used, cv.total, [], 0.0)
    a, b = np.array(cur.seg_a), np.array(cur.seg_b)
    steps, drift_ppm = _steps_and_drift(knots, a, b, fs)
    info = dict(cv.info, model=model, stage="refined", step_refinement=ref_info, pure_windows=int(np.sum(pure)),
                window_extent_s=round(ext, 3), de_drift=passes)
    return Curve(knots, a, b, True, rms, cv.used, cv.total, steps, drift_ppm, info=info)


# ---------------------------------------------------------------- render


def render(x: np.ndarray, delay: np.ndarray, half: int = 16, beta: float = 8.0, chunk: int = 1 << 15) -> np.ndarray:
    """x_al[n] = x(n - delay[n]) by Kaiser-windowed sinc interpolation (2*half taps).

    x is (m,) or (m, ch); delay is (n,) float samples. Out-of-range positions read zeros.
    """
    x2 = x[:, None] if x.ndim == 1 else x
    m, ch = x2.shape
    n = len(delay)
    out = np.zeros((n, ch), dtype=np.float64)
    pad = np.zeros((half + 1, ch))
    xp = np.concatenate([pad, x2, pad], axis=0)      # index shift of half+1
    ks = np.arange(-half + 1, half + 1)              # 2*half taps
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        p = np.arange(a, b, dtype=np.float64) - delay[a:b]
        i0 = np.floor(p).astype(np.int64)
        fr = p - i0
        idx = i0[:, None] + ks[None, :]
        u = fr[:, None] - ks[None, :]
        wts = np.sinc(u) * special.i0(beta * np.sqrt(np.clip(1.0 - (u / half) ** 2, 0.0, 1.0))) / special.i0(beta)
        wts /= wts.sum(axis=1, keepdims=True)
        idx = np.clip(idx + half + 1, 0, len(xp) - 1)     # beyond the ends: the zero padding
        for c in range(ch):
            out[a:b, c] = np.sum(xp[idx, c] * wts, axis=1)
    return out[:, 0] if x.ndim == 1 else out

