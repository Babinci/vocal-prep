"""GPU stage worker for the Kim Mel-Band RoFormer vocal model. Runs in the roformer runtime interpreter as its own process:
load -> run -> write -> exit, so the VRAM is released when the stage ends (per-job tenant of the GPU
policy). Self-contained on purpose: numpy + soundfile + torch + the model code only.

Stages
  kim_vocals       Mel-Band RoFormer vocal model (KimberleyJSN/melbandroformer, MIT), 44.1 kHz stereo in,
                   vocals out (mono input is duplicated, the two output channels are averaged).

Determinism: fp32 only (no autocast), TF32 off, cuDNN deterministic, torch deterministic algorithms,
CUBLAS_WORKSPACE_CONFIG fixed before CUDA initialises, fixed chunk/step layout (a pure function of the
input length), no randomness anywhere.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402


def set_deterministic(threads: int) -> None:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(threads)


def load_model(stage: str, ckpt: Path, cfg_path: Path, device: str):
    with cfg_path.open(encoding="utf-8") as fh:
        cfg = yaml.load(fh, Loader=yaml.FullLoader)          # configs contain !!python/tuple
    kw = dict(cfg["model"])
    if stage == "kim_vocals":
        from audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer import MelBandRoformer
        model = MelBandRoformer(**kw)
    else:
        raise SystemExit(f"unknown stage {stage}")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    return cfg, model.to(device).eval()


def chunk_layout(n: int, chunk: int, overlap: int):
    step = chunk // overlap
    border = chunk - step
    pad = n > 2 * border and border > 0
    total = n + (2 * border if pad else 0)
    return step, border, pad, list(range(0, total, step)), total


@torch.no_grad()
def run(model, x: np.ndarray, cfg, device: str, chunk: int, overlap: int, batch: int) -> np.ndarray:
    """x: (channels, n) float32 at the model's rate. Overlap-add with linear fades (MSST scheme)."""
    n = x.shape[1]
    step, border, pad, starts, total = chunk_layout(n, chunk, overlap)
    s = torch.from_numpy(np.ascontiguousarray(x))
    if pad:
        s = F.pad(s, (border, border), mode="reflect")
    fade = chunk // 10
    win = torch.ones(chunk)
    if fade:
        win[:fade] = torch.linspace(0, 1, fade)
        win[-fade:] = torch.linspace(1, 0, fade)
    out = torch.zeros_like(s, dtype=torch.float64)
    cnt = torch.zeros(s.shape[-1], dtype=torch.float64)
    for b0 in range(0, len(starts), batch):
        group = starts[b0:b0 + batch]
        parts, lens = [], []
        for st in group:
            p = s[:, st:st + chunk]
            ln = p.shape[-1]
            if ln < chunk:
                p = F.pad(p, (0, chunk - ln), mode="reflect" if ln > chunk // 2 else "constant")
            parts.append(p)
            lens.append(ln)
        pred = model(torch.stack(parts).to(device)).detach().to("cpu", torch.float64)
        if pred.ndim == 4:                       # (b, stems, ch, t) -> first stem
            pred = pred[:, 0]
        if pred.ndim == 2:                       # (b, t) -> (b, 1, t)
            pred = pred[:, None]
        for i, (st, ln) in enumerate(zip(group, lens)):
            w = win.clone().double()
            if st == 0 and fade:
                w[:fade] = 1
            if st + step >= s.shape[-1] and fade:
                w[-fade:] = 1
            out[:, st:st + ln] += pred[i, :, :ln] * w[:ln]
            cnt[st:st + ln] += w[:ln]
    if (cnt <= 0).any():
        raise RuntimeError("overlap-add left samples uncovered")
    out /= cnt
    if pad:
        out = out[:, border:-border]
    return out.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["kim_vocals"])
    ap.add_argument("--jobs", type=Path, required=True, help='JSON list of {"input", "output", "stats"}')
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--model-config", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overlap", type=int, default=0, help="0 = model config value (at least 2 is enforced)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--min-free-mib", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gpu-lock", type=Path, default=None, help="optional flock file shared with other GPU jobs")
    a = ap.parse_args()
    set_deterministic(a.threads)
    jobs = json.loads(a.jobs.read_text())
    device = a.device
    fallback = None
    if device == "cuda":
        if not torch.cuda.is_available():
            device, fallback = "cpu", "cuda unavailable"
        else:
            free, _ = torch.cuda.mem_get_info()
            if free / 2 ** 20 < a.min_free_mib:
                device, fallback = "cpu", f"only {free / 2 ** 20:.0f} MiB free VRAM (< {a.min_free_mib})"
    lock = None
    if device == "cuda" and a.gpu_lock is not None:
        lock = a.gpu_lock.open("a")
        fcntl.flock(lock, fcntl.LOCK_EX)                          # serialise with the dereverb remote worker
    t_load = time.monotonic()
    cfg, model = load_model(a.stage, a.ckpt, a.model_config, device)
    load_s = time.monotonic() - t_load
    rate = int(cfg["audio"]["sample_rate"])
    want_ch = int(cfg["audio"].get("num_channels", 1))
    chunk = int(cfg["audio"]["chunk_size"])
    overlap = max(2, a.overlap or int(cfg["inference"].get("num_overlap", 2)))   # 1 would leave unfaded seams
    try:
        from importlib.metadata import version
        asep = version("audio-separator")
    except Exception:
        asep = None
    for j in jobs:
        x, fs = sf.read(j["input"], dtype="float32", always_2d=True)
        x = x.T                                                   # (ch, n)
        if fs != rate:
            raise SystemExit(f"expected {rate} Hz input, got {fs}")
        inp = np.repeat(x[:1], 2, axis=0) if (want_ch == 2 and x.shape[0] == 1) else x[:want_ch]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_run = time.monotonic()
        y = run(model, inp, cfg, device, chunk, overlap, a.batch)
        t_end = time.monotonic()
        y = y.mean(axis=0) if y.shape[0] > 1 else y[0]
        if not np.isfinite(y).all():
            raise SystemExit("non-finite output")
        Path(j["output"]).parent.mkdir(parents=True, exist_ok=True)
        sf.write(j["output"], y.astype(np.float32), rate, subtype="FLOAT")
        stats = dict(stage=a.stage, device=device, fallback=fallback, rate=rate, chunk=chunk, overlap=overlap,
                     batch=a.batch, n=int(x.shape[1]), seconds_audio=round(x.shape[1] / rate, 3),
                     load_s=round(load_s, 3), infer_s=round(t_end - t_run, 3),
                     rtf=round((t_end - t_run) / (x.shape[1] / rate), 4),
                     peak_vram_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device == "cuda" else 0.0,
                     peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                     torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                     audio_separator=asep, gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)
        Path(j["stats"]).write_text(json.dumps(stats, indent=1))
    if lock:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
