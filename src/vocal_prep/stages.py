"""Processing stages.

Contract: every stage takes and returns float64 mono signals at the take's rate with the SAME number
of samples and no time shift. Chains run stage by stage over all files of a project, so each neural
model is loaded once, processes every file in one worker process, and frees its memory (GPU/RAM)
when that process exits, before the next stage starts.

Each stage has an optional auto-skip rule driven by the take's own measurements (``Ctx.analysis`` /
``Ctx.bleed``): a stage that has nothing to fix does not touch the audio. ``Ctx.force`` disables
the rules (used for the research comparison).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import soxr
from scipy import signal

from . import aec as aec_mod
from . import audio_io, dsp, gate

WORKERS = Path(__file__).resolve().parent / "workers"


@dataclass
class Ctx:
    key: str
    fs: int
    work: Path
    refs: list[np.ndarray] = field(default_factory=list)   # beat references aligned to the take timeline
    bleed: dict = field(default_factory=dict)              # detection result
    analysis: dict = field(default_factory=dict)           # take measurements (SNR, reverb, ...)
    force: bool = False


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.concatenate([y, np.zeros(n - len(y))])


def _resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    return x if fs_in == fs_out else soxr.resample(x, fs_in, fs_out, quality="VHQ")


def _pick(cls, kw: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in kw.items() if k in names})


# ---------------------------------------------------------------- studio / GPU courtesy

def wait_for_studio(cfg: dict) -> dict:
    """Optional courtesy hook: before a GPU stage, run ``gpu.busy_cmd`` (if configured) and wait while it exits
    with 2 or 3 ("busy": e.g. your DAW is playing or recording), up to ``gpu.max_wait_s``."""
    g = cfg.get("gpu", {})
    cmd = os.path.expanduser(g.get("busy_cmd") or "")
    if not cmd or not os.path.exists(cmd):
        return dict(studio="no-probe")
    waited = 0
    while True:
        r = subprocess.run([cmd], capture_output=True, text=True, timeout=60)
        state = (r.stdout.strip() or "unknown").split()[0]
        if r.returncode not in (2, 3) or waited >= g.get("max_wait_s", 1800):
            return dict(studio=state, studio_waited_s=waited)
        print(f"    busy_cmd says {state}: waiting 30 s", file=sys.stderr, flush=True)
        time.sleep(30)
        waited += 30


def _run_worker(python: str | None, script: str | list[str], args: list[str], env_extra: dict | None = None) -> None:
    """Run a built-in worker script (``<python> -I workers/<script>``) or, when ``script`` is a command list, an
    external plugin program with the same arguments."""
    env = dict(os.environ)
    env.update(env_extra or {})
    if isinstance(script, list):
        cmd, name = ["nice", "-n", "10"] + script + args, Path(script[0]).name
    else:
        cmd, name = ["nice", "-n", "10", os.path.expanduser(python), "-I", str(WORKERS / script)] + args, script
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        tail = "\n".join((r.stderr or r.stdout).strip().splitlines()[-25:])
        raise RuntimeError(f"{name} failed ({r.returncode}):\n{tail}")


def _worker_batch(items, cfg, stage_name, rate, python, script, extra_args, env_extra=None):
    """Write every item's signal at ``rate``, run one worker process over all of them, read back."""
    jobs, paths = [], []
    for x, ctx in items:
        ctx.work.mkdir(parents=True, exist_ok=True)
        fin, fout, fst = (ctx.work / f"{stage_name}.in.wav", ctx.work / f"{stage_name}.out.wav",
                          ctx.work / f"{stage_name}.stats.json")
        audio_io.write(fin, _resample(x, ctx.fs, rate), rate, "FLOAT")
        jobs.append(dict(input=str(fin), output=str(fout), stats=str(fst)))
        paths.append((fin, fout, fst))
    jf = items[0][1].work.parent / f"{stage_name}.jobs.json"
    jf.write_text(json.dumps(jobs, indent=1))
    _run_worker(python, script, ["--jobs", str(jf)] + extra_args, env_extra)
    out = []
    for (x, ctx), (fin, fout, fst) in zip(items, paths):
        y, _ = audio_io.read_mono(fout)
        st = json.loads(fst.read_text())
        out.append((_fit(_resample(y, rate, ctx.fs), len(x)), st))
        fin.unlink()
        fout.unlink()
    jf.unlink()
    return out


# ---------------------------------------------------------------- stages: batch apply (skip rules: gate.py)

def ap_aec(items, cfg, **kw):
    out = []
    for x, ctx in items:
        if not ctx.refs:
            out.append((None, dict(skipped=True, reason="no beat reference")))
            continue
        t = time.monotonic()
        y, d = aec_mod.cancel(x, ctx.refs, ctx.fs, _pick(aec_mod.AecParams, kw))
        d.update(device="cpu", infer_s=round(time.monotonic() - t, 3))
        out.append((y, d))
    return out


def ap_wpe(items, cfg, taps=12, delay=3, iterations=3, n_fft=1536, hop=384, mix=1.0, **_):
    from nara_wpe.wpe import wpe
    out = []
    for x, ctx in items:
        t = time.monotonic()
        _, _, Z = signal.stft(x, nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary="even", padded=True)
        E = wpe(Z[:, None, :], taps=taps, delay=delay, iterations=iterations, statistics_mode="full")
        _, y = signal.istft(E[:, 0, :], nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary=True)
        y = _fit(y, len(x))
        if mix < 1:
            y = x + mix * (y - x)
        out.append((y, dict(device="cpu", infer_s=round(time.monotonic() - t, 3),
                            rtf=round((time.monotonic() - t) / (len(x) / ctx.fs), 4), peak_vram_mib=0.0)))
    return out


def _gpu_args(cfg: dict, overlap: int) -> list[str]:
    g = cfg.get("gpu", {})
    args = ["--device", g.get("device", "cuda"), "--min-free-mib", str(g.get("min_free_mib", 3000)),
            "--overlap", str(overlap)]
    if g.get("lock_file"):
        args += ["--gpu-lock", os.path.expanduser(g["lock_file"])]
    return args


def _mixed(items, res, mix, studio):
    out = []
    for (x, _), (y, st) in zip(items, res):
        if mix < 1:
            y = x + mix * (y - x)
            st["mix"] = mix
        st.update(studio)
        out.append((y, st))
    return out


def ap_kim(items, cfg, mix=1.0, overlap=0, **_):
    """Kim Mel-Band RoFormer vocal separation (MIT weights), in the roformer runtime."""
    m = cfg["models"]["kim_vocals"]
    studio = wait_for_studio(cfg)
    res = _worker_batch(items, cfg, "kim_vocals", 44100, cfg["runtimes"]["roformer_python"], "roformer_worker.py",
                        ["--stage", "kim_vocals", "--ckpt", os.path.expanduser(m["ckpt"]),
                         "--model-config", os.path.expanduser(m["config"])] + _gpu_args(cfg, overlap))
    return _mixed(items, res, mix, studio)


def plugin_command(cfg: dict, name: str) -> list[str] | None:
    """The command of an optional, separately installed stage plugin (``runtimes.<name>_cmd``), or None."""
    cmd = (cfg.get("runtimes", {}).get(f"{name}_cmd") or "").split()
    if not cmd:
        return None
    exe = os.path.expanduser(cmd[0])
    found = exe if os.path.isfile(exe) else shutil.which(exe)
    return [found] + cmd[1:] if found else None


PLUGIN_MISSING = ("optional GPL-3.0 dereverb plugin vocal-prep-anvuew not installed "
                  "(see README, 'Optional dereverb')")


def near_dry(ctx: Ctx, below: float | None) -> float | None:
    """The take's voice-decay p25 when it is under ``below`` (a nearly dry take), else None. On the public
    benchmark the neural dereverb lowered SI-SDR on the two takes at 0.077-0.079 s and raised it on every take
    at >= 0.10 s or with no measurable decay (scripts/bench_dereverb.py), hence the preset threshold 0.09 s."""
    p25 = ctx.analysis.get("decay_rt60_p25")
    if below is None or ctx.force or p25 is None or p25 >= below:
        return None
    return float(p25)


def ap_anvuew(items, cfg, mix=1.0, overlap=0, fallback=None, near_dry_p25_below=None, **_):
    """anvuew BS-RoFormer room dereverb. Its weights are GPL-3.0, so it is NOT part of this package: it runs
    through the optional ``vocal-prep-anvuew`` plugin (a separate GPL-3.0 program) as a subprocess with the same
    jobs-file protocol as the built-in workers.

    ``fallback`` (``wpe`` parameters, as the presets set it) runs classical WPE (MIT, in this package) instead
    when the plugin is not installed, and on nearly dry takes (``near_dry_p25_below``), where WPE did better.
    Without a fallback a missing plugin skips the stage, with that reason. Each record says what ran."""
    cmd = plugin_command(cfg, "anvuew")
    use_wpe = {}
    for n, (_, ctx) in enumerate(items):
        p25 = near_dry(ctx, near_dry_p25_below) if fallback is not None else None
        if p25 is not None:
            use_wpe[n] = f"nearly dry take (voice decay p25 {p25:.3f} s < {near_dry_p25_below:.3f} s): WPE instead"
        elif cmd is None and fallback is not None:
            use_wpe[n] = PLUGIN_MISSING + ": WPE instead"
    out: list = [None] * len(items)
    if use_wpe:
        for n, (y, st) in zip(use_wpe, ap_wpe([items[n] for n in use_wpe], cfg, **dict(fallback))):
            out[n] = (y, dict(st, ran="wpe", reason=use_wpe[n]))
    neural = [n for n in range(len(items)) if n not in use_wpe]
    if neural and cmd is None:
        for n in neural:
            out[n] = (None, dict(skipped=True, reason=PLUGIN_MISSING))
    elif neural:
        m = cfg["models"]["anvuew_dereverb"]
        studio = wait_for_studio(cfg)
        sub = [items[n] for n in neural]
        res = _worker_batch(sub, cfg, "anvuew_dereverb", 44100, None, cmd,
                            ["--ckpt", os.path.expanduser(m["ckpt"]), "--model-config", os.path.expanduser(m["config"])]
                            + _gpu_args(cfg, overlap))
        for n, (y, st) in zip(neural, _mixed(sub, res, mix, studio)):
            out[n] = (y, dict(st, ran="anvuew"))
    return out


def ap_dfn3(items, cfg, atten_lim_db=12.0, post_filter=False, threads=4, **_):
    args = ["--model-dir", os.path.expanduser(cfg["models"]["dfn3"]["dir"]), "--atten-lim", str(atten_lim_db),
            "--threads", str(threads)] + (["--post-filter"] if post_filter else [])
    return _worker_batch(items, cfg, "dfn3", 48000, cfg["runtimes"]["dfn_python"], "dfn_worker.py", args,
                         env_extra={"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)})


def ap_deplosive(items, cfg, **kw):
    out = []
    for x, ctx in items:
        y, d = dsp.deplosive(x, ctx.fs, _pick(dsp.DeplosiveParams, kw))
        d["device"] = "cpu"
        out.append((y, d))
    return out


def ap_highpass(items, cfg, cutoff_hz=40.0, order=2, **_):
    return [(dsp.highpass(x, ctx.fs, cutoff_hz, order), dict(cutoff_hz=cutoff_hz, device="cpu")) for x, ctx in items]


def ap_deess(items, cfg, **kw):
    out = []
    for x, ctx in items:
        y, d = dsp.deess(x, ctx.fs, _pick(dsp.DeessParams, kw))
        out.append((y, d))
    return out


STAGES = {                      # name: (skip rule or None, batch apply)
    "aec": (gate.skip_no_bleed, ap_aec),
    "kim_vocals": (lambda ctx, auto=False, **kw: gate.skip_no_bleed(ctx, auto=auto), ap_kim),
    "anvuew_dereverb": (gate.skip_dry, ap_anvuew),
    "wpe": (gate.skip_dry, ap_wpe),
    "dfn3": (gate.skip_quiet, ap_dfn3),
    "deplosive": (None, ap_deplosive),
    "highpass": (None, ap_highpass),
    "deess": (None, ap_deess),
}


def run_chain(signals: dict[str, np.ndarray], ctxs: dict[str, Ctx], steps: list[dict], cfg: dict
              ) -> tuple[dict[str, np.ndarray], dict[str, list[dict]]]:
    """Run ``steps`` over every signal (stage-major). Returns outputs and per-file step records."""
    cur = {k: np.asarray(v, dtype=np.float64) for k, v in signals.items()}
    logs: dict[str, list[dict]] = {k: [] for k in cur}
    for i, step in enumerate(steps):
        params = dict(step)
        name = params.pop("stage")
        skip, apply = STAGES[name]
        todo = []
        for k in cur:
            reason = skip(ctxs[k], **params) if skip else None
            if reason:
                logs[k].append(dict(index=i, stage=name, params=params, skipped=True, reason=reason))
            else:
                todo.append(k)
        t0 = time.monotonic()
        if todo:
            res = apply([(cur[k], ctxs[k]) for k in todo], cfg, **params)
            for k, (y, st) in zip(todo, res):
                rec = dict(index=i, stage=name, params=params)
                rec.update(st)
                if y is not None:
                    if len(y) != len(cur[k]) or not np.all(np.isfinite(y)):
                        raise RuntimeError(f"stage {name} broke the length/finite contract on {k}")
                    rec["sha256_out"] = audio_io.array_sha256(y)
                    cur[k] = y
                logs[k].append(rec)
        print(f"    {name:16s} ran on {len(todo)}/{len(cur)} file(s) in {time.monotonic() - t0:.1f} s",
              file=sys.stderr, flush=True)
    return cur, logs
