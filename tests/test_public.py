"""Release contracts, CPU only, no model files: determinism, no absolute paths in what we write, WAV mode,
the measurement gates, and the model-download hash check.

  uv run --group dev pytest -q tests
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vocal_prep import audio_io, bench, clean, gate, models, pipeline, stages, synth

CPU_CHAIN = [
    {"stage": "aec", "auto": True, "n_fft": 2048, "hop": 512, "taps": 24, "pre": 1, "block_s": 8.0,
     "irls_iters": 2, "reg": 0.001, "res_strength": 0.0},
    {"stage": "deplosive"},
    {"stage": "highpass", "cutoff_hz": 40.0},
]


def _cfg(tmp_path: Path):
    cfg, sha = pipeline.load_config(pipeline.ROOT / "configs" / "default.yaml")
    cfg["work_dir"] = str(tmp_path / "work")
    cfg["chains"]["cpu"] = CPU_CHAIN
    cfg["output"]["auto"] = {"bleed": "cpu", "no_bleed": "cpu"}
    return cfg, sha


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A short speaker-bleed export built from a synthetic 'voice' (filtered noise bursts) and the procedural beat."""
    d = tmp_path_factory.mktemp("bench")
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
    return bench.build(d, d / "voice.wav", 0.0, 30.0, d / "beat.wav", 0.0, cond)


def test_procedural_beat_is_deterministic():
    a, b = synth.procedural_beat(5.0), synth.procedural_beat(5.0)
    assert a.shape == (5 * 48000, 2) and np.array_equal(a, b)
    assert abs(np.max(np.abs(a)) - 10 ** (-1 / 20)) < 1e-9


def test_run_is_bit_identical_and_writes_no_absolute_paths(project, tmp_path):
    cfg, sha = _cfg(tmp_path)
    m1 = pipeline.process(project, cfg, sha, ["cpu"], out_suffix="_a")
    m2 = pipeline.process(project, cfg, sha, ["cpu"], out_suffix="_b")
    assert m1["files"]["vocal"]["bleed"]["detectable"]              # the beat was found, so AEC ran
    assert "aec" in [s["stage"] for s in m1["results"]["cpu"]["vocal"]["steps"] if not s.get("skipped")]
    assert m1["results"]["cpu"]["vocal"]["sha256"] == m2["results"]["cpu"]["vocal"]["sha256"]
    root = project.parent
    for suffix in ("_a", "_b"):
        rpp_text = (root / f"{project.stem}{suffix}.rpp").read_text(encoding="utf-8")
        man_text = (root / f"{project.stem}{suffix}.manifest.json").read_text(encoding="utf-8")
        for text in (rpp_text, man_text):
            assert str(root) not in text and str(Path.home()) not in text and str(tmp_path) not in text
        files = [ln.split('"')[1] for ln in rpp_text.splitlines() if ln.strip().startswith("FILE ")]
        assert files and all(not f.startswith(("/", "\\")) and ":" not in f for f in files), files


def test_verify_reports_zero_difference(project, tmp_path):
    cfg, sha = _cfg(tmp_path)
    m = pipeline.process(project, cfg, sha, ["cpu"], verify=True, out_suffix="_v")
    assert m["results"]["cpu"]["vocal"]["determinism_max_abs_diff"] == 0.0


def test_originals_are_never_written(project, tmp_path):
    root = project.parent
    before = {p: audio_io.sha256_file(p) for p in [project, root / "Media" / "vocal.wav", root / "Media" / "beat.wav"]}
    cfg, sha = _cfg(tmp_path)
    pipeline.process(project, cfg, sha, ["cpu"], out_suffix="_o")
    assert before == {p: audio_io.sha256_file(p) for p in before}


def test_clean_wav_mode(project, tmp_path):
    cfg, sha = _cfg(tmp_path)
    root = project.parent
    vocal = tmp_path / "my take.wav"
    vocal.write_bytes((root / "Media" / "vocal.wav").read_bytes())
    info = clean.clean(vocal, root / "Media" / "beat.wav", None, cfg, sha, chain="auto")
    out = tmp_path / "my take [prep cpu].wav"
    assert info["output"] == out.name and out.exists()
    assert audio_io.info(out)["frames"] == audio_io.info(vocal)["frames"]
    assert info["bleed"]["detectable"] and info["chain"] == "cpu"
    side = json.loads(out.with_suffix(".json").read_text())
    assert str(tmp_path) not in json.dumps(side)
    info2 = clean.clean(vocal, root / "Media" / "beat.wav", tmp_path / "again.wav", cfg, sha, chain="auto")
    assert info2["output_sha256"] == info["output_sha256"]           # WAV mode is deterministic too


def test_gates():
    ctx = SimpleNamespace(bleed={"detectable": False}, analysis={"decay_rt60_p10": 0.03, "snr_db": 60.0}, force=False)
    assert gate.skip_no_bleed(ctx) and gate.skip_dry(ctx) and gate.skip_quiet(ctx)
    ctx.force = True
    assert not (gate.skip_no_bleed(ctx) or gate.skip_dry(ctx) or gate.skip_quiet(ctx))
    ctx = SimpleNamespace(bleed={"detectable": True}, analysis={"decay_rt60_p10": 0.2, "snr_db": 30.0}, force=False)
    assert not (gate.skip_no_bleed(ctx) or gate.skip_dry(ctx) or gate.skip_quiet(ctx))
    per = {"a": {"bleed": {"detectable": False}, "sidecar": {"heard": True}}}
    assert gate.choose_preset(per)["chain"] == "speaker"
    per = {"a": {"bleed": {"detectable": False}, "sidecar": None}}
    assert gate.choose_preset(per)["chain"] == "headphones"


def test_gpl_dereverb_is_skipped_without_the_plugin(tmp_path):
    cfg, _ = _cfg(tmp_path)
    cfg["runtimes"]["anvuew_cmd"] = "vocal-prep-anvuew-not-installed-here"
    ctx = stages.Ctx(key="k", fs=48000, work=tmp_path)
    (y, st), = stages.ap_anvuew([(np.zeros(10), ctx)], cfg)
    assert y is None and st["skipped"] and "not installed" in st["reason"]


def _preset_dereverb(cfg):
    step = dict(next(s for s in cfg["chains"]["headphones"] if s["stage"] == "anvuew_dereverb"))
    step.pop("stage")
    return step


def test_presets_fall_back_to_wpe_without_the_plugin(tmp_path):
    cfg, _ = _cfg(tmp_path)
    cfg["runtimes"]["anvuew_cmd"] = "vocal-prep-anvuew-not-installed-here"
    step = _preset_dereverb(cfg)
    x = np.random.default_rng(0).standard_normal(48000) * 0.1
    ctx = stages.Ctx(key="k", fs=48000, work=tmp_path, analysis={"decay_rt60_p25": 0.12})
    (y, st), = stages.ap_anvuew([(x, ctx)], cfg, **step)
    (y_wpe, _), = stages.ap_wpe([(x, ctx)], cfg, **step["fallback"])
    assert st["ran"] == "wpe" and "not installed" in st["reason"] and np.array_equal(y, y_wpe)


def test_nearly_dry_takes_get_wpe_even_with_the_plugin(tmp_path):
    cfg, _ = _cfg(tmp_path)
    cfg["runtimes"]["anvuew_cmd"] = "true"             # "installed"; never called for these takes
    step = _preset_dereverb(cfg)
    x = np.random.default_rng(1).standard_normal(48000) * 0.1
    ctx = stages.Ctx(key="k", fs=48000, work=tmp_path, analysis={"decay_rt60_p25": 0.078})
    (y, st), = stages.ap_anvuew([(x, ctx)], cfg, **step)
    assert st["ran"] == "wpe" and "nearly dry" in st["reason"] and y is not None
    assert stages.near_dry(ctx, 0.09) == 0.078
    assert stages.near_dry(stages.Ctx(key="k", fs=48000, work=tmp_path, analysis={"decay_rt60_p25": 0.10}), 0.09) is None
    assert stages.near_dry(stages.Ctx(key="k", fs=48000, work=tmp_path, analysis={}), 0.09) is None   # unmeasurable: neural
    assert stages.near_dry(stages.Ctx(key="k", fs=48000, work=tmp_path, analysis={"decay_rt60_p25": 0.05},
                                      force=True), 0.09) is None


def test_only_the_presets_carry_the_dereverb_rules(tmp_path):
    cfg, _ = _cfg(tmp_path)
    for name, steps in cfg["chains"].items():
        for s in steps:
            if s["stage"] == "anvuew_dereverb":
                assert ("fallback" in s) == (name in ("speaker", "headphones")), name


def test_model_fetch_refuses_a_wrong_hash(tmp_path):
    payload = tmp_path / "weights.bin"
    payload.write_bytes(b"not the real model")
    good = hashlib.sha256(payload.read_bytes()).hexdigest()
    m = {"url": payload.as_uri(), "ckpt": str(tmp_path / "dst" / "w.ckpt"), "sha256": "0" * 64}
    with pytest.raises(SystemExit):
        models.fetch({"models": {"x": m}})
    assert not Path(m["ckpt"]).exists()
    m["sha256"] = good
    assert models.fetch({"models": {"x": m}})["x"]["installed"]


def test_shipped_config_has_no_machine_paths():
    text = (pipeline.ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    assert "/home/" not in text and "/mnt/" not in text and "C:\\" not in text
