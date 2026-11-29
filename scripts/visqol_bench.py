"""ViSQOL v3 audio mode (48 kHz, Python port visqol-python 3.8.0) on the synthetic benchmark. Numbers only.

  runtimes/eval/.venv/bin/python -I visqol_bench.py BENCH_DIR CHAINS OUT_JSON [CONDITION,...]
Every degraded file is first scaled by the least-squares gain onto the reference (ViSQOL compares
spectro-temporal patterns; a loudness offset should not count as a quality difference).
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from visqol import VisqolApi

bench, chains, out = Path(sys.argv[1]), sys.argv[2].split(","), Path(sys.argv[3])
only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
api = VisqolApi()
api.create(mode="audio")
res = {}
with tempfile.TemporaryDirectory(dir=str(bench)) as td:
    td = Path(td)
    for d in sorted(x for x in bench.iterdir() if (x / "truth").is_dir() and (only is None or x.name in only)):
        row = {}
        for ref_name in ("target_dry", "target_room"):
            ref, fs = sf.read(str(d / "truth" / f"{ref_name}.wav"), dtype="float64")
            rp = td / "ref.wav"
            sf.write(str(rp), ref.astype(np.float32), fs, subtype="FLOAT")
            cands = {"mixture": d / "Media" / "vocal.wav"}
            cands.update({c: d / "Media" / f"vocal [bench {c}].wav" for c in chains})
            for k, p in cands.items():
                if not p.exists():
                    continue
                y, _ = sf.read(str(p), dtype="float64")
                y = y[: len(ref)]
                g = float(np.dot(y, ref[: len(y)]) / (np.dot(y, y) + 1e-20))
                dp = td / "deg.wav"
                sf.write(str(dp), (y * g).astype(np.float32), fs, subtype="FLOAT")
                row.setdefault(k, {})[f"moslqo_vs_{ref_name.split('_')[1]}"] = round(float(api.measure(str(rp), str(dp)).moslqo), 3)
        res[d.name] = row
        print(d.name, json.dumps(row), flush=True)
out.write_text(json.dumps(res, indent=1))
