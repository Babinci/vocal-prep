"""One command: rec_booth export folder (REAPER project) in, enhanced takes + sibling *_enhanced.rpp out.

The original project and its WAVs are never written to (their hashes are checked before and after).
For every vocal file the project plays:
  1. measure the take (noise floor, SNR, voice decay, plosives, loudness)       analysis.measure
  2. find the beat inside it and fit the Bluetooth delay curve                   analysis.detect_bleed
  3. run the chain stage by stage over all files                                  stages.run_chain
  4. one scalar gain: match the original's loudness, true peak <= ceiling        loudness.gain_to
  5. write "<name> [prep <chain>].wav" (same sample count, 24-bit, no dither) next to the original
Then the sibling project gets the enhanced file as an extra TAKE in every item that plays the original
(selected), with new deterministic GUIDs and the same relative Media/ path style.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from . import __version__, analysis, audio_io, gate, loudness, rpp, stages


ROOT = Path(__file__).resolve().parents[2]          # repository root (source install)
PATH_KEYS = ("ckpt", "config", "zip", "dir")


def resolve_path(p: str) -> str:
    """'~' = home; a relative path is relative to the repository root."""
    q = Path(os.path.expanduser(p))
    return str(q if q.is_absolute() else ROOT / q)


def load_config(path: Path) -> tuple[dict, str]:
    """Load the YAML config and resolve its paths. The SHA-256 is of the file as written (what the manifest
    records), so the same file gives the same hash on every machine."""
    raw = Path(path).read_bytes()
    cfg = yaml.safe_load(raw.decode("utf-8"))
    cfg["work_dir"] = resolve_path(cfg.get("work_dir", "~/.cache/vocal-prep/runs"))
    for k, v in list(cfg.get("runtimes", {}).items()):
        if k.endswith("_python") and v:
            cfg["runtimes"][k] = resolve_path(v)
    for m in cfg.get("models", {}).values():
        for k in PATH_KEYS:
            if m.get(k):
                m[k] = resolve_path(m[k])
    return cfg, hashlib.sha256(raw).hexdigest()


def default_config_path() -> Path:
    """$VOCAL_PREP_CONFIG, else ~/.config/vocal-prep/config.yaml if it exists, else the shipped default."""
    env = os.environ.get("VOCAL_PREP_CONFIG")
    if env:
        return Path(env)
    user = Path.home() / ".config" / "vocal-prep" / "config.yaml"
    return user if user.exists() else ROOT / "configs" / "default.yaml"


def _beat_lag_offset(proj: rpp.Project, beat_file: str) -> float:
    """(SOFFS - POSITION) of the beat item, so priors become take-time minus beat-file-time."""
    for it in proj.items:
        for t in it.takes:
            if t.file == beat_file:
                return t.soffs - it.position
    return 0.0


SIDECAR_KEYS = ("v", "heard", "output", "latencyMs", "jumps", "maxJumpMs", "driftMs", "dropouts", "pnr", "coverage",
                "reportedJumps", "reportedMaxJumpMs", "reportedDriftMs", "reportedNoiseMs", "appVersion", "reason")


def read_sidecar(path: Path) -> dict | None:
    """rec_booth's ``<take>.wav.bt.json`` (TakeAligner.writeSidecar), if the export has one: the summary facts
    plus the number of delay-map segments and events. Read only; a malformed file is reported, not fatal."""
    if not path.exists():
        return None
    try:
        j = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return dict(error=f"unreadable: {type(e).__name__}")
    out = {k: j[k] for k in SIDECAR_KEYS if k in j}
    out["segments"] = len(j.get("segments", []))
    out["events"] = len(j.get("events", []))
    out["reported_segments"] = len(j.get("reportedSegments", []))
    return out


def enhanced_name(file_str: str, chain: str, label_fmt: str) -> str:
    p = Path(file_str)
    return str(p.with_name(f"{p.stem} {label_fmt.format(chain=chain)}{p.suffix}"))


def process(rpp_path: Path, cfg: dict, cfg_sha: str, chains: list[str], select: str | None = None,
            force: bool = False, verify: bool = False, files: list[str] | None = None,
            out_suffix: str = "_enhanced") -> dict:
    t_start = time.monotonic()
    rpp_path = Path(rpp_path).resolve()
    root = rpp_path.parent
    proj = rpp.parse(rpp_path)
    beat_files, vocal_files = rpp.vocal_files(proj)
    if files:
        vocal_files = [v for v in vocal_files if v in files or Path(v).name in files]
    if not vocal_files:
        raise SystemExit("no vocal files found in the project")
    protected = {str(rpp_path): audio_io.sha256_file(rpp_path)}
    for f in beat_files + vocal_files:
        protected[str(root / f)] = audio_io.sha256_file(root / f)

    beat = None
    beat_off = 0.0
    if beat_files:
        beat, bfs = audio_io.read(root / beat_files[0])
        beat_off = _beat_lag_offset(proj, beat_files[0])
    run_id = hashlib.sha256((cfg_sha + "|" + "|".join(protected[str(root / f)] for f in vocal_files)
                             + "|" + ",".join(chains) + f"|force={force}").encode()).hexdigest()[:12]
    work = Path(cfg["work_dir"]) / run_id

    # ---- measure + detect
    sig, ctx_base, fs_all, per_file = {}, {}, None, {}
    for vf in vocal_files:
        y, fs = audio_io.read_mono(root / vf)
        fs_all = fs_all or fs
        key = Path(vf).stem
        meas = analysis.measure(y, fs)
        bleed, refs = ({"detectable": False, "reason": "no beat in project"}, [])
        if beat is not None:
            if bfs != fs:
                raise SystemExit(f"beat rate {bfs} != take rate {fs}")
            priors = [p - beat_off for p in rpp.placement_prior(proj, vf)]
            bleed, refs = analysis.detect_bleed(y, beat, fs, priors, cfg)
        sig[key] = y
        ctx_base[key] = dict(fs=fs, refs=refs, bleed=bleed, analysis=meas)
        per_file[key] = dict(file=vf, frames=len(y), rate=fs, sha256=protected[str(root / vf)], input=meas,
                             bleed={k: v for k, v in bleed.items() if k != "curve"}, bleed_curve=bleed.get("curve"),
                             sidecar=read_sidecar(root / (vf + ".bt.json")))
        print(f"  {vf}: SNR {meas['snr_db']} dB, decay p10 {meas['decay_rt60_p10']} s, "
              f"bleed {'detected' if bleed.get('detectable') else 'not detected'}", file=sys.stderr, flush=True)

    # ---- preset: "auto" = the speaker preset when the beat is in the take (found here, or heard by rec_booth
    #      according to its .bt.json), otherwise the headphones preset. One decision per project (one session,
    #      one playback route); the reason is kept in the manifest.
    out_cfg = cfg["output"]
    auto_map = out_cfg.get("auto", {"bleed": "speaker", "no_bleed": "headphones"})
    auto_choice = gate.choose_preset(per_file, auto_map)
    auto_chain, found, heard = auto_choice["chain"], auto_choice["bleed_found_in"], auto_choice["rec_booth_heard_in"]
    if "auto" in chains:
        chains = list(dict.fromkeys(auto_chain if c == "auto" else c for c in chains))
        print(f"  auto preset: {auto_chain} (bleed found in {len(found)}, heard by rec_booth in {len(heard)} "
              f"of {len(per_file)} files)", file=sys.stderr, flush=True)
    rec = out_cfg.get("recommended_chain")
    if rec == "auto":
        rec = auto_chain
    if select == "auto":
        select = auto_chain

    # ---- chains
    results = {}
    for chain in chains:
        steps = cfg["chains"][chain]
        print(f"  chain {chain}", file=sys.stderr, flush=True)
        reps = 2 if verify else 1
        finals = []
        for rep in range(reps):
            ctxs = {k: stages.Ctx(key=k, work=work / f"rep{rep}" / chain / k, force=force, **ctx_base[k]) for k in sig}
            outs, logs = stages.run_chain(sig, ctxs, steps, cfg)
            finals.append((outs, logs))
        outs, logs = finals[0]
        det = None
        if verify:
            det = {k: float(np.max(np.abs(finals[0][0][k] - finals[1][0][k]))) for k in outs}
        chain_res = {}
        for k, y_out in outs.items():
            y_in = sig[k]
            fs = ctx_base[k]["fs"]
            g, gst = loudness.gain_to(y_out, fs, mode=out_cfg.get("level", "match"), reference=y_in,
                                      ceiling_dbtp=out_cfg.get("ceiling_dbtp", -1.0))
            y_fin = y_out * g
            vf = per_file[k]["file"]
            new_file = enhanced_name(vf, chain, out_cfg.get("take_label", "[prep {chain}]"))
            dst = root / new_file
            if str(dst) in protected:
                raise SystemExit("refusing to overwrite an original file")
            audio_io.write(dst, y_fin, fs, out_cfg.get("subtype", "PCM_24"))
            check = audio_io.info(dst)
            if check["frames"] != per_file[k]["frames"]:
                raise RuntimeError(f"{dst}: {check['frames']} frames != original {per_file[k]['frames']}")
            chain_res[k] = dict(file=new_file, sha256=audio_io.sha256_file(dst), gain=gst, steps=logs[k],
                                output=analysis.measure(audio_io.read_mono(dst)[0], fs),
                                determinism_max_abs_diff=None if det is None else det[k])
        results[chain] = chain_res

    # ---- sibling project
    chosen = select if select in chains else (rec if rec in chains else chains[-1])
    order = [c for c in chains if c != chosen] + [chosen]
    text = None
    cur = proj
    added = {}
    tmp = rpp_path.with_name(rpp_path.stem + out_suffix + ".rpp.tmp")
    for c in order:
        mapping = {per_file[k]["file"]: results[c][k]["file"] for k in results[c]}
        text, added[c] = rpp.add_takes(cur, mapping, out_cfg.get("take_label", "[prep {chain}]").format(chain=c),
                                       select=(c == chosen), guid_seed=f"vocal_prep|{run_id}|{c}")
        tmp.write_text(text, encoding="utf-8", newline="")
        cur = rpp.parse(tmp)
        cur.path = rpp_path
    out_rpp = rpp_path.with_name(rpp_path.stem + out_suffix + ".rpp")
    if out_rpp == rpp_path:
        raise SystemExit("refusing to overwrite the original project")
    tmp.replace(out_rpp)

    # ---- originals untouched?
    changed = [p for p, h in protected.items() if audio_io.sha256_file(Path(p)) != h]
    if changed:
        raise RuntimeError(f"originals changed: {changed}")
    manifest = dict(tool="vocal_prep", version=__version__, run_id=run_id, config_sha256=cfg_sha,
                    project=str(rpp_path.name), enhanced_project=out_rpp.name, selected_chain=chosen,
                    chains={c: cfg["chains"][c] for c in chains}, auto_choice=auto_choice,
                    takes_added=added, force_all_stages=force,
                    originals_unchanged=True, files=per_file, results=results,
                    wall_s=round(time.monotonic() - t_start, 1))
    mpath = out_rpp.with_suffix(".manifest.json")
    mpath.write_text(json.dumps(manifest, indent=1, default=float))
    print(f"  wrote {out_rpp.name} ({sum(added.values())} takes added) and {mpath.name}", file=sys.stderr)
    return manifest
