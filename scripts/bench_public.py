"""Public, reproducible benchmark: anyone can re-run it and get the same numbers.

Sources (nothing personal, nothing copyrighted):
  voice  LibriVox "Antymonachomachia" part 1 (Ignacy Krasicki, read in Polish), CC0 1.0, downloaded from
         archive.org and checked by SHA-1 (the hash archive.org publishes)
  beat   synth.procedural_beat(): a boom-bap beat generated from scratch, seeded

Every condition folder looks exactly like a rec_booth export (project + Media/beat + Media/vocal), so the
benchmark runs the real `vocal-prep run` pipeline, including bleed detection. Truth signals stay in truth/.

  uv run python scripts/bench_public.py OUT_DIR [--config C] [--chains raw,headphones,speaker] [--dur 40]

Writes OUT_DIR/bench-results.json and OUT_DIR/bench-results.md (numbers only).
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

from vocal_prep import audio_io, bench, metrics, pipeline, synth

VOICE_URL = "https://archive.org/download/antymonachomachia_pn_librivox/antymonachomachia_1_krasicki.mp3"
VOICE_SHA1 = "6b93517155064485ad5e9ab85e3a6617cc3605b1"


def fetch_voice(dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(VOICE_URL, headers={"User-Agent": "vocal-prep-bench"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        if hashlib.sha1(data).hexdigest() != VOICE_SHA1:
            raise SystemExit("voice file SHA-1 mismatch; not using it")
        dst.write_bytes(data)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--chains", default="raw,headphones,speaker")
    ap.add_argument("--dur", type=float, default=40.0)
    a = ap.parse_args()

    cfg, sha = pipeline.load_config(a.config or pipeline.default_config_path())
    cfg["output"]["take_label"] = "[bench {chain}]"
    chains = a.chains.split(",")
    src = a.out / "source"
    voice = fetch_voice(src / "voice-cc0.mp3")
    beat_path = src / "beat-procedural.wav"
    if not beat_path.exists():
        audio_io.write(beat_path, synth.procedural_beat(200.0), 48000, "PCM_24")
    plan = {  # condition -> (voice start s, beat start s)
        "spk_ser-5": (40.0, 20.0), "spk_ser0": (150.0, 70.0), "spk_ser+5": (40.0, 70.0),
        "spk_ser+10": (150.0, 20.0), "headphones_leak": (40.0, 40.0), "noisy_room": (150.0, 40.0),
    }
    results = {}
    for c in bench.default_conditions():
        d = a.out / c.name
        rpp_path = d / f"{c.name}.rpp"
        if not rpp_path.exists():
            vs, bs = plan[c.name]
            bench.build(a.out, voice, vs, a.dur, beat_path, bs, c)
        print(f"== {c.name}", flush=True)
        m = pipeline.process(rpp_path, cfg, sha, chains, out_suffix="_bench")
        fs = 48000
        t_dry, _ = audio_io.read_mono(d / "truth" / "target_dry.wav")
        t_room, _ = audio_io.read_mono(d / "truth" / "target_room.wav")
        bleed, _ = audio_io.read_mono(d / "truth" / "bleed.wav")
        mask = np.load(d / "truth" / "vocal_mask.npy")
        mix, _ = audio_io.read_mono(d / "Media" / "vocal.wav")
        info = m["files"]["vocal"]
        row = dict(bleed_detected=info["bleed"].get("detectable"), auto_choice=m["auto_choice"]["chain"], chains={})
        for ch in chains:
            r = m["results"][ch]["vocal"]
            y, _ = audio_io.read_mono(d / r["file"])
            row["chains"][ch] = dict(
                si_sdr_dry=round(metrics.si_sdr(y, t_dry), 2), si_sdr_room=round(metrics.si_sdr(y, t_room), 2),
                lsd_dry=round(metrics.lsd(y, t_dry, fs), 2),
                **({k: round(float(v), 2) for k, v in metrics.bleed_metrics(mix, y, bleed, mask).items()}
                   if np.any(bleed) else {}),
                stages_run=[s["stage"] for s in r["steps"] if not s.get("skipped")],
                stages_skipped={s["stage"]: s.get("reason") for s in r["steps"] if s.get("skipped")},
                peak_vram_mib=max([s.get("peak_vram_mib", 0) or 0 for s in r["steps"]] + [0]),
                infer_s=round(sum((s.get("infer_s") or 0) for s in r["steps"]), 2),
                sha256=r["sha256"])
        results[c.name] = row
        print(json.dumps({k: {kk: v[kk] for kk in ("si_sdr_dry", "stages_run")} for k, v in row["chains"].items()}),
              flush=True)
    meta = dict(config_sha256=sha, voice=dict(url=VOICE_URL, sha1=VOICE_SHA1, licence="CC0-1.0"),
                beat="synth.procedural_beat(200.0, seed=7)", dur_s=a.dur, chains=chains)
    (a.out / "bench-results.json").write_text(json.dumps(dict(meta=meta, results=results), indent=1, default=float))
    def cell(row, chain, key, fmt="{:.1f}"):
        v = row["chains"][chain].get(key)
        return "–" if v is None else fmt.format(v)

    lines = ["| condition | beat found → preset | SI-SDR dB (raw → headphones → speaker) | LSD dB (raw → auto) "
             "| beat left in pauses, dB (headphones / speaker) |",
             "|---|---|---|---|---|"]
    for name, row in sorted(results.items()):
        auto = row["auto_choice"]
        lines.append(f"| {name} | {'yes' if row['bleed_detected'] else 'no'} → {auto} "
                     f"| {' → '.join(cell(row, c, 'si_sdr_dry') for c in ('raw', 'headphones', 'speaker'))} "
                     f"| {cell(row, 'raw', 'lsd_dry')} → {cell(row, auto, 'lsd_dry')} "
                     f"| {cell(row, 'headphones', 'beat_in_pause_out_db', '{:.0f}')} / "
                     f"{cell(row, 'speaker', 'beat_in_pause_out_db', '{:.0f}')} |")
    (a.out / "bench-results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
