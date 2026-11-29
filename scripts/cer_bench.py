"""Polish Whisper CER check on the synthetic benchmark (hallucination / intelligibility guard).

Runs in any interpreter that has faster-whisper 1.2.1 (e.g. `uv run --with faster-whisper==1.2.1`):
  <python> -I cer_bench.py BENCH_DIR CHAINS OUT_JSON [--device cuda|cpu]
For every condition, the clean dry vocal is transcribed as the reference; every chain output and the raw
mixture are scored as character error rate against it (the CHANGE in CER is what matters, not the value).
Transcripts exist only in memory: only the CER numbers are written, nothing is printed but numbers.
"""

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

from faster_whisper import WhisperModel


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


ap = argparse.ArgumentParser()
ap.add_argument("bench", type=Path)
ap.add_argument("chains")
ap.add_argument("out", type=Path)
ap.add_argument("--device", default="cuda")
ap.add_argument("--model", default="large-v3")
ap.add_argument("--vad", action="store_true", help="Silero VAD before decoding (drops silent stretches)")
ap.add_argument("--only", default=None, help="comma-separated condition names")
a = ap.parse_args()
ctype = "float16" if a.device == "cuda" else "int8"
model = WhisperModel(a.model, device=a.device, compute_type=ctype, cpu_threads=8)
opts = dict(language="pl", beam_size=5, temperature=0.0, condition_on_previous_text=False, vad_filter=a.vad)


def transcribe(p: Path) -> str:
    segs, _ = model.transcribe(str(p), **opts)
    return norm(" ".join(s.text for s in segs))


res = {}
t0 = time.monotonic()
only = set(a.only.split(",")) if a.only else None
for d in sorted(x for x in a.bench.iterdir() if (x / "truth").is_dir() and (only is None or x.name in only)):
    ref = transcribe(d / "truth" / "target_dry.wav")
    row = {"ref_chars": len(ref)}
    cands = {"mixture": d / "Media" / "vocal.wav", "target_room": d / "truth" / "target_room.wav"}
    for ch in a.chains.split(","):
        cands[ch] = d / "Media" / f"vocal [bench {ch}].wav"
    for k, p in cands.items():
        if not p.exists():
            continue
        h = transcribe(p)
        row[k] = round(lev(h, ref) / max(len(ref), 1), 4)
        row.setdefault("_chars", {})[k] = len(h)
    res[d.name] = row
    print(d.name, json.dumps(row), flush=True)
res["_meta"] = dict(model=a.model, device=a.device, compute_type=ctype, seconds=round(time.monotonic() - t0, 1),
                    options=opts)
a.out.write_text(json.dumps(res, indent=1))
