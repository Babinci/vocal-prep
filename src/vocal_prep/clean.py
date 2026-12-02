"""Standalone mode for any DAW: one vocal WAV (and optionally the beat it was recorded over) in, one cleaned WAV out.

  vocal-prep clean vocal.wav                      # headphones take: dereverb/denoise/de-plosive, as measured
  vocal-prep clean vocal.wav --beat beat.wav      # speaker take: also removes the beat that leaked into the mic
  vocal-prep clean vocal.wav --beat beat.wav --out cleaned.wav --chain speaker

The beat must be the file that was playing while you recorded, starting together with the take (the usual case
when you record over a beat in a DAW or on a phone). Small offsets, clock drift and Bluetooth re-buffer jumps are
found by the aligner. Internally this builds a throw-away two-track REAPER project in the work directory and runs
the same pipeline as ``vocal-prep run``, so both modes give the same audio for the same input.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soxr

from . import analysis, audio_io, gate, pipeline

TRACK = """  <TRACK
    NAME "{name}"
    VOLPAN 1 0 -1 -1 1
    MUTESOLO 0 0 0
    NCHAN 2
    <ITEM
      POSITION 0
      SNAPOFFS 0
      LENGTH {length}
      LOOP 0
      ALLTAKES 0
      FADEIN 0 0.003 0 0 0 0 0
      FADEOUT 0 0.003 0 0 0 0 0
      MUTE 0 0
      NAME "{item}"
      VOLPAN 1 0 1 -1
      SOFFS {soffs}
      PLAYRATE 1 1 0 -1 0 0.0025
      CHANMODE 0
      <SOURCE WAVE
        FILE "{file}"
      >
    >
  >
"""


def _project(rate: int, vocal_len: float, beat_len: float | None, soffs: float) -> str:
    head = f'<REAPER_PROJECT 0.1 "7.0/vocal-prep" 0\n  RIPPLE 0\n  AUTOXFADE 0\n  TEMPO 120 4 4\n  SAMPLERATE {rate} 1 0\n'
    body = ""
    if beat_len is not None:
        body += TRACK.format(name="Beat", length=f"{beat_len:.6f}", item="beat", soffs="0", file="Media/beat.wav")
    body += TRACK.format(name="Vocal 1", length=f"{vocal_len:.6f}", item="Take 1", soffs=f"{soffs:.6f}",
                         file="Media/vocal.wav")
    return head + body + ">\n"


def metrics(vocal: Path, beat: Path | None, cfg: dict, latency_ms: float = 0.0, force: bool = False) -> dict:
    """Pre-check for ASR / podcast pipelines: measurements + gate decisions for one take, no stage runs.

    Measures the vocal (``analysis.measure``: SNR, decay, plosives, loudness), detects beat bleed
    when ``--beat`` is given, and evaluates the measurement gates (AEC / dereverb / denoise) that
    decide which stages a later ``clean`` would run. Pure CPU; writes nothing.
    """
    vocal = Path(vocal).resolve()
    y, fs = audio_io.read(vocal)
    if y.ndim == 2 and y.shape[1] > 1:
        y = y.mean(axis=1)
    y = y.reshape(-1)
    meas = analysis.measure(y, fs)
    bleed: dict = {"detectable": False, "reason": "no beat given"}
    if beat is not None:
        b, bfs = audio_io.read(Path(beat))
        if bfs != fs:
            b = np.stack([soxr.resample(b[:, c], bfs, fs, quality="VHQ") for c in range(b.shape[1])], axis=1)
        priors = [latency_ms / 1000.0] if latency_ms else []
        bleed, _refs = analysis.detect_bleed(y, b, fs, priors, cfg)
    ctx = SimpleNamespace(bleed=bleed, analysis=meas, force=force)

    def _decision(fn):
        reason = fn(ctx)
        return {"run": reason is None, "reason": reason}

    gates = {"aec": _decision(gate.skip_no_bleed),
             "dereverb": _decision(gate.skip_dry),
             "denoise": _decision(gate.skip_quiet)}
    auto = gate.choose_preset({"vocal": {"bleed": bleed, "sidecar": None}},
                              cfg.get("output", {}).get("auto"))
    return dict(input=vocal.name, beat=Path(beat).name if beat else None,
                measurements=meas,
                bleed={k: v for k, v in bleed.items() if k != "curve"},
                gates=gates, auto_chain=auto["chain"])


def clean(vocal: Path, beat: Path | None, out: Path | None, cfg: dict, cfg_sha: str, chain: str = "auto",
          latency_ms: float = 0.0, force: bool = False) -> dict:
    vocal = Path(vocal).resolve()
    y, fs = audio_io.read(vocal)
    if y.ndim == 2 and y.shape[1] > 1:
        y = y.mean(axis=1)
    y = y.reshape(-1)
    run = Path(cfg["work_dir"]) / "clean" / audio_io.sha256_file(vocal)[:12]
    if run.exists():
        shutil.rmtree(run)
    (run / "Media").mkdir(parents=True)
    audio_io.write(run / "Media" / "vocal.wav", y, fs, "FLOAT")
    beat_len = None
    if beat is not None:
        b, bfs = audio_io.read(Path(beat))
        if bfs != fs:
            b = np.stack([soxr.resample(b[:, c], bfs, fs, quality="VHQ") for c in range(b.shape[1])], axis=1)
        audio_io.write(run / "Media" / "beat.wav", b, fs, "FLOAT")
        beat_len = len(b) / fs
    rpp_path = run / "session.rpp"
    rpp_path.write_text(_project(fs, len(y) / fs, beat_len, latency_ms / 1000.0), encoding="utf-8")
    m = pipeline.process(rpp_path, cfg, cfg_sha, [chain], force=force)
    used = m["selected_chain"]
    produced = run / m["results"][used]["vocal"]["file"]
    out = Path(out) if out else vocal.with_name(f"{vocal.stem} [prep {used}].wav")
    if out.resolve() == vocal:
        raise SystemExit("refusing to overwrite the input")
    shutil.copyfile(produced, out)
    info = dict(input=vocal.name, beat=Path(beat).name if beat else None, output=out.name, chain=used,
                auto_choice=m["auto_choice"], config_sha256=cfg_sha, version=m["version"],
                steps=m["results"][used]["vocal"]["steps"], gain=m["results"][used]["vocal"]["gain"],
                input_measurements=m["files"]["vocal"]["input"], bleed=m["files"]["vocal"]["bleed"],
                output_sha256=audio_io.sha256_file(out))
    out.with_suffix(".json").write_text(json.dumps(info, indent=1, default=float))
    return info
