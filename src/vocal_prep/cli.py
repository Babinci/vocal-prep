"""vocal-prep: clean up phone-recorded vocals offline, without touching the original recording.

  vocal-prep run  "<export>/<project>.rpp"                      # REAPER project in, *_enhanced.rpp with a cleaned 2nd take
  vocal-prep run  "<project>.rpp" --chains raw,headphones,speaker --label "[cmp {chain}]"   # several chains as takes
  vocal-prep run  "<project>.rpp" --verify                      # also prove the run is bit-identical when repeated
  vocal-prep clean vocal.wav [--beat beat.wav] [--out out.wav]  # any DAW: WAV in, cleaned WAV out
  vocal-prep clean vocal.wav --metrics-json            # pre-check: measurements + gate decisions as JSON, no stages run
  vocal-prep models [fetch [--with-optional]]                   # model status / download (SHA-256 checked)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import pipeline


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None,
                   help="YAML config (default: $VOCAL_PREP_CONFIG, ~/.config/vocal-prep/config.yaml, or the shipped one)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vocal-prep", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process a REAPER project (.rpp), e.g. a rec_booth export")
    r.add_argument("rpp", type=Path)
    _common(r)
    r.add_argument("--chains", default=None, help="comma list; 'auto' = speaker or headphones preset (default: the config's recommended chain)")
    r.add_argument("--select", default=None, help="chain whose take is selected (default: recommended)")
    r.add_argument("--force-all-stages", action="store_true", help="ignore the auto-skip rules")
    r.add_argument("--verify", action="store_true", help="run twice and report max_abs_diff per file")
    r.add_argument("--files", default=None, help="comma list of vocal WAV names to process (default: all)")
    r.add_argument("--suffix", default="_enhanced")
    r.add_argument("--label", default=None, help="take label format, e.g. \"[cmp {chain}]\"")

    c = sub.add_parser("clean", help="clean one vocal WAV (any DAW); writes '<name> [prep <chain>].wav' + .json")
    c.add_argument("vocal", type=Path)
    c.add_argument("--beat", type=Path, default=None, help="the beat that was playing while you recorded")
    c.add_argument("--out", type=Path, default=None)
    c.add_argument("--chain", default="auto")
    c.add_argument("--latency-ms", type=float, default=0.0, help="known output latency (a hint for the aligner)")
    c.add_argument("--force-all-stages", action="store_true")
    c.add_argument("--metrics-json", action="store_true",
                   help="print measurements + gate decisions as JSON and exit, without running any stage")
    _common(c)

    m = sub.add_parser("models", help="show or fetch model weights")
    m.add_argument("action", nargs="?", choices=["status", "fetch"], default="status")
    m.add_argument("--only", default=None, help="comma list of model names")
    m.add_argument("--with-optional", action="store_true", help="also the optional GPL-3.0 dereverb weights")
    _common(m)

    a = ap.parse_args(argv)
    try:
        os.nice(5)                       # stay behind interactive audio work
    except OSError:
        pass
    cfg, sha = pipeline.load_config(a.config or pipeline.default_config_path())

    if a.cmd == "models":
        from . import models
        res = models.fetch(cfg, a.only.split(",") if a.only else None, a.with_optional) if a.action == "fetch" \
            else models.status(cfg)
        print(json.dumps(res, indent=1))
        return 0 if all(v["installed"] or v["optional"] for v in res.values()) else 1

    if a.cmd == "clean":
        from . import clean
        if a.metrics_json:
            info = clean.metrics(a.vocal, a.beat, cfg, latency_ms=a.latency_ms, force=a.force_all_stages)
            print(json.dumps(info, indent=1, default=float))
            return 0
        info = clean.clean(a.vocal, a.beat, a.out, cfg, sha, chain=a.chain, latency_ms=a.latency_ms,
                           force=a.force_all_stages)
        print(json.dumps({k: info[k] for k in ("output", "chain", "auto_choice", "output_sha256")}, indent=1))
        return 0

    if a.label:
        cfg["output"]["take_label"] = a.label
    chains = a.chains.split(",") if a.chains else [cfg["output"]["recommended_chain"]]
    unknown = [ch for ch in chains if ch not in cfg["chains"] and ch != "auto"]
    if unknown:
        ap.error(f"unknown chain(s): {unknown}; config has {list(cfg['chains'])}")
    res = pipeline.process(a.rpp, cfg, sha, chains, select=a.select, force=a.force_all_stages, verify=a.verify,
                           files=a.files.split(",") if a.files else None, out_suffix=a.suffix)
    summary = dict(enhanced_project=res["enhanced_project"], selected_chain=res["selected_chain"],
                   takes_added=res["takes_added"], wall_s=res["wall_s"])
    if a.verify:
        summary["determinism_max_abs_diff"] = {ch: max(v["determinism_max_abs_diff"] for v in res["results"][ch].values())
                                               for ch in res["results"]}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
