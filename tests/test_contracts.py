"""Fast checks of the contracts the pipeline promises (CPU only, synthetic signals, no model files needed).

  ~/.local/bin/uv run --group dev pytest -q tests
"""
from pathlib import Path

import re
import numpy as np
from scipy import signal

from vocal_prep import align, bench, dsp, loudness, metrics, rpp

FS = 48000


def _beat(n: int, seed: int = 0) -> np.ndarray:
    """Drum-like decaying bursts on a 16th grid (random spectra, so no exact repetition) plus a bass tone."""
    rng = np.random.default_rng(seed)
    x = 0.02 * rng.standard_normal(n)
    for h in range(0, n, FS // 8):
        m = min(3000, n - h)
        burst = signal.lfilter([1.0], [1.0, -rng.uniform(-0.9, 0.9)], rng.standard_normal(m))
        x[h:h + m] += burst * np.exp(-np.arange(m) / rng.uniform(200, 900)) * rng.uniform(0.2, 1.0)
    return x + 0.1 * np.sin(2 * np.pi * 55 * np.arange(n) / FS)


def test_aligner_recovers_drift_and_jump():
    dur = 30.0
    n = int(dur * FS)
    x = _beat(n + FS)
    k = np.arange(n)
    D = 0.21 * FS + 60e-6 * k + np.where(k >= 0.55 * n, 0.012 * FS, 0.0)       # 60 ppm, 12 ms jump at 16.5 s
    bleed = signal.sosfilt(signal.butter(2, 150, "high", fs=FS, output="sos"), align.render(x, D))
    rng = np.random.default_rng(1)
    voice = signal.lfilter([1.0], [1.0, -0.95], rng.standard_normal(n)) * 0.02
    y = bleed + voice
    co = align.coarse_offset(y, x, FS, prior=0.2 * FS)
    tr = align.track(y, x, FS, co.lag)
    cv = align.fit_curve(tr, dur, FS)
    assert cv.detectable
    cv = align.refine_curve(y, x, FS, tr, cv)
    err = cv.at(k, FS) - D
    err -= np.median(err)                                  # a constant offset is the filter's delay, harmless
    assert np.percentile(np.abs(err), 95) < 1.5, np.percentile(np.abs(err), 95)
    assert abs(cv.drift_ppm - 60.0) < 2.0, cv.drift_ppm
    assert len(cv.steps) == 1 and abs(cv.steps[0][0] - 16.5) < 0.15, cv.steps


def test_render_is_fractional_delay():
    """Sum of tones up to 12 kHz delayed by 10.25 samples: the 32-tap Kaiser sinc must match the exact shift."""
    t = np.arange(FS, dtype=np.float64)
    freqs = [110.0, 997.0, 4321.0, 8000.0, 12000.0]
    x = sum(np.sin(2 * np.pi * f * t / FS + i) for i, f in enumerate(freqs))
    exact = sum(np.sin(2 * np.pi * f * (t - 10.25) / FS + i) for i, f in enumerate(freqs))
    y = align.render(x, np.full(FS, 10.25))
    err = np.max(np.abs(y - exact)[100:-100]) / np.max(np.abs(exact))
    assert err < 1e-3, err


def test_add_takes_writes_a_second_take(tmp_path: Path):
    p = tmp_path / "p.rpp"
    p.write_text(bench.RPP.format(beat_len="10", voc_len="9.5", soffs="0.150000"), encoding="utf-8")
    proj = rpp.parse(p)
    text, added = rpp.add_takes(proj, {"Media/vocal.wav": "Media/vocal [prep x].wav"}, "[prep x]", select=True,
                                guid_seed="seed")
    text2, _ = rpp.add_takes(proj, {"Media/vocal.wav": "Media/vocal [prep x].wav"}, "[prep x]", select=True,
                             guid_seed="seed")
    assert added == 1 and text == text2                    # deterministic GUIDs
    q = tmp_path / "q.rpp"
    q.write_text(text, encoding="utf-8")
    p2 = rpp.parse(q)
    voc = [it for it in p2.items if any(t.file == "Media/vocal.wav" for t in it.takes)]
    assert len(voc) == 1 and len(p2.items) == len(proj.items)              # same item, no new or overlapping item
    takes = voc[0].takes
    assert [t.file for t in takes] == ["Media/vocal.wav", "Media/vocal [prep x].wav"]
    assert takes[1].selected and not takes[0].selected
    assert takes[1].soffs == takes[0].soffs
    assert text.count("TAKE SEL") == 1 and "GUID {" in text


def test_add_takes_in_a_multi_take_item(tmp_path: Path):
    """rec_booth exports alternative takes as item takes: every processed take gets a cleaned twin in the SAME
    item, and the twin of the take that was playing becomes the one selected (exactly one TAKE SEL)."""
    base = bench.RPP.format(beat_len="10", voc_len="9.5", soffs="0.150000")
    second = ('        FILE "Media/vocal.wav"\n      >\n'
              '      TAKE SEL\n      NAME "Take 2"\n      VOLPAN 1 0 1 -1\n      SOFFS 0.3\n'
              '      PLAYRATE 1 1 0 -1 0 0.0025\n      CHANMODE 0\n      GUID {00000000-0000-0000-0000-000000000002}\n'
              '      <SOURCE WAVE\n        FILE "Media/vocal2.wav"\n      >\n')
    text0 = base.replace('        FILE "Media/vocal.wav"\n      >\n', second, 1)
    p = tmp_path / "m.rpp"
    p.write_text(text0, encoding="utf-8")
    proj = rpp.parse(p)
    orig = [it for it in proj.items if any(t.file == "Media/vocal2.wav" for t in it.takes)][0]
    assert [t.selected for t in orig.takes] == [False, True]
    mapping = {"Media/vocal.wav": "Media/vocal [prep x].wav", "Media/vocal2.wav": "Media/vocal2 [prep x].wav"}
    text, added = rpp.add_takes(proj, mapping, "[prep x]", select=True, guid_seed="seed")
    assert added == 2
    q = tmp_path / "m2.rpp"
    q.write_text(text, encoding="utf-8")
    p2 = rpp.parse(q)
    assert len(p2.items) == len(proj.items)
    it = [it for it in p2.items if any(t.file == "Media/vocal2.wav" for t in it.takes)][0]
    assert [t.file for t in it.takes] == ["Media/vocal.wav", "Media/vocal2.wav",
                                          "Media/vocal [prep x].wav", "Media/vocal2 [prep x].wav"]
    assert [t.selected for t in it.takes] == [False, False, False, True]
    assert it.takes[3].soffs == it.takes[1].soffs == 0.3 and it.takes[2].soffs == it.takes[0].soffs
    assert text.count("TAKE SEL") == 1 and len(set(re.findall(r"GUID (\{[^}]+\})", text))) == len(re.findall(r"GUID ", text))


def test_level_gain_respects_true_peak_ceiling():
    t = np.arange(FS) / FS
    x = 0.3 * np.sin(2 * np.pi * FS / 4 * t + np.pi / 4)   # sample peaks 0.212, true peak 0.3
    tp = loudness.true_peak(x, FS)
    assert abs(tp - 0.3) < 0.01
    g, st = loudness.gain_to(x, FS, mode="lufs", target_lufs=0.0, ceiling_dbtp=-1.0)
    assert loudness.db(loudness.true_peak(x * g, FS)) <= -1.0 + 1e-6


def test_dsp_stages_keep_length_and_timing():
    rng = np.random.default_rng(3)
    x = signal.lfilter([1.0], [1.0, -0.9], rng.standard_normal(5 * FS)) * 0.05
    x[FS:FS + 2400] += np.hanning(2400) * 0.8              # a low-frequency "pop"
    for y in (dsp.highpass(x, FS, 40.0), dsp.deplosive(x, FS, dsp.DeplosiveParams())[0]):
        assert len(y) == len(x) and np.all(np.isfinite(y))
        assert abs(metrics.lag_ms(y, x, FS)) < 0.5
