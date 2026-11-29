"""CPU stage worker for DeepFilterNet3 (DeepFilterNet 0.5.6, code MIT/Apache-2.0, weights from the
v0.5.6 tag). Runs in runtimes/dfn/.venv as its own process. 48 kHz mono in, same length out
(pad=True compensates the STFT delay). ``--atten-lim`` caps the suppression in dB: the output is
lim * noisy + (1 - lim) * enhanced in the STFT domain, so some natural room tone always remains.

Determinism: CPU only, fixed thread count, no randomness; the GRU state is reset per file.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True, help='JSON list of {"input", "output", "stats"}')
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--atten-lim", type=float, default=12.0)
    ap.add_argument("--post-filter", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    from df.enhance import enhance, init_df
    t0 = time.monotonic()
    model, state, _ = init_df(str(a.model_dir), post_filter=a.post_filter, log_level="ERROR", epoch="best")
    load_s = time.monotonic() - t0
    for j in json.loads(a.jobs.read_text()):
        x, fs = sf.read(j["input"], dtype="float32", always_2d=True)
        if fs != state.sr():
            raise SystemExit(f"expected {state.sr()} Hz input, got {fs}")
        audio = torch.from_numpy(np.ascontiguousarray(x[:, :1].T))
        t1 = time.monotonic()
        y = enhance(model, state, audio, pad=True, atten_lim_db=a.atten_lim if a.atten_lim > 0 else None)
        t2 = time.monotonic()
        y = y.numpy()[0]
        if len(y) != x.shape[0] or not np.isfinite(y).all():
            raise SystemExit("length mismatch or non-finite output")
        Path(j["output"]).parent.mkdir(parents=True, exist_ok=True)
        sf.write(j["output"], y.astype(np.float32), fs, subtype="FLOAT")
        Path(j["stats"]).write_text(json.dumps(dict(
            stage="dfn3", device="cpu", threads=a.threads, atten_lim_db=a.atten_lim, post_filter=a.post_filter,
            n=int(x.shape[0]), seconds_audio=round(x.shape[0] / fs, 3), load_s=round(load_s, 3),
            infer_s=round(t2 - t1, 3), rtf=round((t2 - t1) / (x.shape[0] / fs), 4), peak_vram_mib=0.0,
            peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            torch=torch.__version__), indent=1))


if __name__ == "__main__":
    main()
