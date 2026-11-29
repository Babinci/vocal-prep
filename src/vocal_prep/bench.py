"""Synthetic benchmark: rec_booth-style export folders with known ground truth.

Each condition folder looks exactly like a rec_booth export (project + Media/beat + Media/vocal), so
the benchmark exercises the real command, including bleed detection and the wrong-latency prior.
The truth/ subfolder holds what the pipeline never sees: the dry voice, the voice in the room, the
bleed and noise components, the true delay curve and the voice-activity mask.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soxr

from . import audio_io, synth

RPP = """<REAPER_PROJECT 0.1 "7.0/rec_booth" 1795629765
  RIPPLE 0
  AUTOXFADE 0
  TEMPO 120 4 4
  SAMPLERATE 48000 1 0
  <TRACK
    NAME "Beat"
    VOLPAN 0.3981071711 0 -1 -1 1
    MUTESOLO 0 0 0
    NCHAN 2
    <ITEM
      POSITION 0
      SNAPOFFS 0
      LENGTH {beat_len}
      LOOP 0
      ALLTAKES 0
      FADEIN 0 0.003 0 0 0 0 0
      FADEOUT 0 0.003 0 0 0 0 0
      MUTE 0 0
      NAME "beat"
      VOLPAN 1 0 1 -1
      SOFFS 0
      PLAYRATE 1 1 0 -1 0 0.0025
      CHANMODE 0
      <SOURCE WAVE
        FILE "Media/beat.wav"
      >
    >
  >
  <TRACK
    NAME "Vocal 1"
    VOLPAN 1 0 -1 -1 1
    MUTESOLO 0 0 0
    NCHAN 2
    <ITEM
      POSITION 0
      SNAPOFFS 0
      LENGTH {voc_len}
      LOOP 0
      ALLTAKES 0
      FADEIN 0 0.003 0 0 0 0 0
      FADEOUT 0 0.003 0 0 0 0 0
      MUTE 0 0
      NAME "Take 1"
      VOLPAN 1 0 1 -1
      SOFFS {soffs}
      PLAYRATE 1 1 0 -1 0 0.0025
      CHANMODE 0
      <SOURCE WAVE
        FILE "Media/vocal.wav"
      >
    >
  >
>
"""


def _load48(path: Path, start_s: float, dur_s: float | None, mono: bool) -> np.ndarray:
    x, fs = audio_io.read(path)
    if fs != 48000:
        x = np.stack([soxr.resample(x[:, c], fs, 48000, quality="VHQ") for c in range(x.shape[1])], axis=1)
    a = int(start_s * 48000)
    b = len(x) if dur_s is None else a + int(dur_s * 48000)
    x = x[a:b]
    return x.mean(axis=1) if mono else x


def build(out: Path, vocal_path: Path, vocal_start_s: float, dur_s: float, beat_path: Path, beat_start_s: float,
          cond: synth.Condition, reported_latency_ms: float = 150.0) -> Path:
    """Write one condition folder; returns the project path."""
    fs = 48000
    d = out / cond.name
    (d / "Media").mkdir(parents=True, exist_ok=True)
    (d / "truth").mkdir(exist_ok=True)
    vocal = _load48(vocal_path, vocal_start_s, dur_s, mono=True)
    beat = _load48(beat_path, beat_start_s, dur_s + 2.0, mono=False)
    # the app starts the beat and the recording together; the take hears beat(t - latency(t))
    res = synth.make(vocal, beat, fs, cond, beat_offset_s=0.0)
    mix = res["mix"]
    peak = np.max(np.abs(mix))
    if peak > 0.89:                      # keep the synthetic "phone" recording below clipping
        g = 0.89 / peak
        for k in ("mix", "target_dry", "target_room", "bleed", "noise"):
            res[k] = res[k] * g
    audio_io.write(d / "Media" / "vocal.wav", res["mix"], fs, "PCM_24")
    audio_io.write(d / "Media" / "beat.wav", beat, fs, "PCM_24")
    for k in ("target_dry", "target_room", "bleed", "noise"):
        audio_io.write(d / "truth" / f"{k}.wav", res[k], fs, "FLOAT")
    np.save(d / "truth" / "vocal_mask.npy", res["vocal_mask"])
    np.save(d / "truth" / "delay_samples.npy", res["delay"].astype(np.float32))
    meta = dict(condition=asdict(cond), vocal=dict(file=vocal_path.name, start_s=vocal_start_s, dur_s=dur_s),
                beat=dict(file=beat_path.name, start_s=beat_start_s), reported_latency_ms=reported_latency_ms,
                true_delay_ms_start=float(res["delay"][0] / fs * 1000), true_delay_ms_end=float(res["delay"][-1] / fs * 1000))
    (d / "truth" / "meta.json").write_text(json.dumps(meta, indent=1))
    rpp_path = d / f"{cond.name}.rpp"
    rpp_path.write_text(RPP.format(beat_len=f"{len(beat) / fs:.10f}".rstrip("0"), voc_len=f"{len(mix) / fs:.10f}".rstrip("0"),
                                   soffs=f"{reported_latency_ms / 1000:.6f}"), encoding="utf-8")
    return rpp_path


def default_conditions() -> list[synth.Condition]:
    C = synth.Condition
    return [
        C("spk_ser-5", ser_db=-5.0, seed=11),
        C("spk_ser0", ser_db=0.0, seed=12),
        C("spk_ser+5", ser_db=5.0, seed=13),
        C("spk_ser+10", ser_db=10.0, seed=14),
        C("headphones_leak", ser_db=30.0, headphone=True, seed=15, vocal_rt60=0.2, vocal_drr_db=14.0),
        C("noisy_room", ser_db=None, seed=16, noise_dbfs=-50.0, vocal_rt60=0.45, vocal_drr_db=6.0),
    ]
