"""Does the dereverb stage earn its place? A paired comparison on the public benchmark.

Each condition is processed three ways, identical except for the dereverb step:
  anvuew  the optional GPL-3.0 neural dereverb (vocal-prep-anvuew plugin)
  wpe     classical WPE dereverberation (nara-wpe, MIT), the permissive alternative
  none    no dereverb
for both presets (speaker: AEC + Kim + … ; headphones: …). The preset `auto` would pick is the one that counts.

Conditions: the 6 of bench_public.py plus 6 more with other seeds, voice and beat excerpts (12 paired samples).
Same sources: the CC0 LibriVox voice and the generated beat; nothing personal.

  uv run python scripts/bench_dereverb.py OUT_DIR [--config C] [--dur 40]

OUT_DIR can be bench_public.py's output folder (its 6 projects and sources are reused). Writes
OUT_DIR/dereverb-results.json and OUT_DIR/dereverb-results.md.
"""

import argparse
import copy
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_public import fetch_voice  # noqa: E402

from vocal_prep import analysis, audio_io, bench, metrics, pipeline, synth  # noqa: E402

PLAN = {  # condition -> (voice start s, beat start s)
    "spk_ser-5": (40.0, 20.0), "spk_ser0": (150.0, 70.0), "spk_ser+5": (40.0, 70.0),
    "spk_ser+10": (150.0, 20.0), "headphones_leak": (40.0, 40.0), "noisy_room": (150.0, 40.0),
    "spk_ser-5_b": (250.0, 110.0), "spk_ser0_b": (330.0, 140.0), "spk_ser+5_b": (250.0, 140.0),
    "spk_ser+10_b": (330.0, 110.0), "headphones_leak_b": (250.0, 100.0), "noisy_room_b": (330.0, 100.0),
}
VARIANTS = ("anvuew", "wpe", "none", "preset")   # anvuew = neural step alone; preset = the shipped step (V1b rules)


def conditions() -> list[synth.Condition]:
    base = bench.default_conditions()
    return base + [dataclasses.replace(c, name=c.name + "_b", seed=c.seed + 100) for c in base]


def add_chains(cfg: dict) -> dict:
    """speaker_<v> / headphones_<v> for each variant, built from the shipped presets (only the dereverb differs)."""
    chains = cfg["chains"]
    wpe = next(s for s in chains["light"] if s["stage"] == "wpe")
    for preset in ("speaker", "headphones"):
        for v in VARIANTS:
            steps = []
            for s in chains[preset]:
                if s["stage"] == "anvuew_dereverb":
                    if v == "preset":
                        steps.append(copy.deepcopy(s))
                    elif v == "anvuew":
                        steps.append({k: val for k, val in s.items() if k not in ("fallback", "near_dry_p25_below")})
                    elif v == "wpe":
                        steps.append(copy.deepcopy(wpe))
                else:
                    steps.append(copy.deepcopy(s))
            chains[f"{preset}_{v}"] = steps
    return {k: chains[k] for k in chains if k.endswith(VARIANTS)}


def ci95(d: np.ndarray) -> tuple[float, float, float]:
    m = float(np.mean(d))
    if len(d) < 2:
        return m, m, m
    h = float(stats.t.ppf(0.975, len(d) - 1) * stats.sem(d)) if np.std(d) > 0 else 0.0
    return m, m - h, m + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--dur", type=float, default=40.0)
    a = ap.parse_args()

    cfg, sha = pipeline.load_config(a.config or pipeline.default_config_path())
    cfg["output"]["take_label"] = "[dr {chain}]"
    added = add_chains(cfg)
    run_chains = ["raw"] + [f"{p}_{v}" for p in ("speaker", "headphones") for v in VARIANTS]
    src = a.out / "source"
    voice = fetch_voice(src / "voice-cc0.mp3")
    beat_path = src / "beat-procedural.wav"
    if not beat_path.exists():
        audio_io.write(beat_path, synth.procedural_beat(200.0), 48000, "PCM_24")

    rows = {}
    for c in conditions():
        d = a.out / c.name
        rpp_path = d / f"{c.name}.rpp"
        if not rpp_path.exists():
            vs, bs = PLAN[c.name]
            bench.build(a.out, voice, vs, a.dur, beat_path, bs, c)
        print(f"== {c.name}", flush=True)
        m = pipeline.process(rpp_path, cfg, sha, run_chains, out_suffix="_dr")
        t_dry, fs = audio_io.read_mono(d / "truth" / "target_dry.wav")
        t_room, _ = audio_io.read_mono(d / "truth" / "target_room.wav")
        auto = m["auto_choice"]["chain"]
        row = dict(auto=auto, chains={})
        for ch in run_chains:
            r = m["results"][ch]["vocal"]
            y, _ = audio_io.read_mono(d / r["file"])
            row["chains"][ch] = dict(
                si_sdr_dry=round(metrics.si_sdr(y, t_dry), 3), si_sdr_room=round(metrics.si_sdr(y, t_room), 3),
                lsd_dry=round(metrics.lsd(y, t_dry, fs), 3),
                decay_rt60_p25=analysis.measure(y, fs).get("decay_rt60_p25"),
                dereverb_ran=[s["stage"] for s in r["steps"]
                              if s["stage"] in ("anvuew_dereverb", "wpe") and not s.get("skipped")],
                skipped={s["stage"]: s.get("reason") for s in r["steps"] if s.get("skipped")},
                sha256=r["sha256"])
        rows[c.name] = row
        print(json.dumps({k: v["si_sdr_dry"] for k, v in row["chains"].items()}), flush=True)

    # paired differences on the preset auto picked
    summary = {}
    for metric in ("si_sdr_dry", "lsd_dry", "decay_rt60_p25"):
        for v in ("anvuew", "wpe", "preset"):
            diffs = [r["chains"][f"{r['auto']}_{v}"][metric] - r["chains"][f"{r['auto']}_none"][metric]
                     for r in rows.values()
                     if r["chains"][f"{r['auto']}_{v}"][metric] is not None
                     and r["chains"][f"{r['auto']}_none"][metric] is not None]
            m_, lo, hi = ci95(np.array(diffs, dtype=float))
            summary[f"{metric}:{v}-none"] = dict(n=len(diffs), mean=round(m_, 3), ci95=[round(lo, 3), round(hi, 3)])
    meta = dict(config_sha256=sha, added_chains=added, variants=VARIANTS, dur_s=a.dur, plan=PLAN)
    (a.out / "dereverb-results.json").write_text(
        json.dumps(dict(meta=meta, rows=rows, summary=summary), indent=1, default=float))

    lines = ["| condition | auto | SI-SDR dB: none / wpe / anvuew / preset | LSD dB: none / wpe / anvuew / preset "
             "| room decay p25 s: none / wpe / anvuew / preset |", "|---|---|---|---|---|"]
    for name, r in sorted(rows.items()):
        c = r["chains"]

        def trio(k, f="{:.2f}"):
            return " / ".join("–" if c[f"{r['auto']}_{v}"][k] is None else f.format(c[f"{r['auto']}_{v}"][k])
                              for v in ("none", "wpe", "anvuew", "preset"))
        lines.append(f"| {name} | {r['auto']} | {trio('si_sdr_dry')} | {trio('lsd_dry')} "
                     f"| {trio('decay_rt60_p25', '{:.3f}')} |")
    lines += ["", "| paired difference vs none (auto preset) | n | mean | 95% CI |", "|---|---|---|---|"]
    for k, s in summary.items():
        lines.append(f"| {k} | {s['n']} | {s['mean']:+.3f} | [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] |")
    (a.out / "dereverb-results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
