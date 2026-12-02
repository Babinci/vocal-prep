"""`--metrics-json` pre-check: measurements + gate decisions, no stage runs.

  uv run --group dev pytest -q tests/test_metrics.py
"""

import json
from pathlib import Path

import numpy as np
import pytest

from vocal_prep import audio_io, bench, clean, pipeline, synth
from vocal_prep.cli import main as cli_main


@pytest.fixture(scope="module")
def speaker_take(tmp_path_factory):
    """A short speaker-bleed export (same construction as test_public's fixture)."""
    d = tmp_path_factory.mktemp("metrics")
    fs = 48000
    rng = np.random.default_rng(3)
    n = 32 * fs
    voice = np.zeros(n)
    for s in np.arange(0.5, 31.0, 1.3):                  # syllable-like bursts with pauses between them
        i, m = int(s * fs), int(0.6 * fs)
        env = np.sin(np.linspace(0, np.pi, m)) ** 2
        voice[i:i + m] += env * np.convolve(rng.standard_normal(m), np.hanning(64), "same")
    audio_io.write(d / "voice.wav", voice / np.max(np.abs(voice)) * 0.5, fs, "FLOAT")
    audio_io.write(d / "beat.wav", synth.procedural_beat(36.0), fs, "FLOAT")
    cond = synth.Condition("spk_test", ser_db=0.0, seed=21)
    proj = bench.build(d, d / "voice.wav", 0.0, 30.0, d / "beat.wav", 0.0, cond)
    media = proj.parent / "Media"
    return media / "vocal.wav", media / "beat.wav"


def _cfg():
    cfg, _sha = pipeline.load_config(pipeline.ROOT / "configs" / "default.yaml")
    return cfg


def test_metrics_without_beat_reports_measurements_and_gates(speaker_take):
    vocal, _beat = speaker_take
    before = {p.name for p in vocal.parent.iterdir()}
    info = clean.metrics(vocal, None, _cfg())
    assert info["input"] == "vocal.wav" and info["beat"] is None
    meas = info["measurements"]
    for key in ("snr_db", "decay_rt60_p10", "plosives", "lufs", "lra", "crest_db", "seconds"):
        assert key in meas, key
    assert info["bleed"] == {"detectable": False, "reason": "no beat given"}
    gates = info["gates"]
    assert set(gates) == {"aec", "dereverb", "denoise"}
    for g in gates.values():
        assert isinstance(g["run"], bool) and (g["reason"] is None or isinstance(g["reason"], str))
    assert gates["aec"] == {"run": False, "reason": "beat bleed not detectable (headphones, or far below the room noise)"}
    assert info["auto_chain"] == "headphones"
    assert {p.name for p in vocal.parent.iterdir()} == before  # writes nothing


def test_metrics_with_beat_detects_bleed_and_runs_aec(speaker_take):
    vocal, beat = speaker_take
    info = clean.metrics(vocal, beat, _cfg())
    assert info["bleed"]["detectable"] is True
    assert info["gates"]["aec"] == {"run": True, "reason": None}
    assert info["auto_chain"] == "speaker"


def test_metrics_json_cli_prints_parseable_json_and_writes_nothing(speaker_take, tmp_path, capsys):
    vocal, _beat = speaker_take
    assert cli_main(["clean", str(vocal), "--metrics-json"]) == 0
    out = capsys.readouterr().out
    info = json.loads(out)
    assert info["input"] == "vocal.wav"
    assert "measurements" in info and "gates" in info and "bleed" in info
    assert str(tmp_path) not in out and str(vocal.parent) not in out  # no absolute paths
    assert not list(Path(vocal).parent.glob("*[prep*"))  # no cleaned output written
