"""WAV reading/writing with exact sample counts.

Inside the pipeline audio is float64: mono vocals as (n,), beats as (n, ch).
Intermediates are written as 32-bit float WAV; the REAPER take as 24-bit PCM
(rec_booth's own format) quantised without dither, so the file is a pure
function of the input.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(x: np.ndarray) -> str:
    """Hash of the float32 rendering of a signal (what an intermediate WAV would contain)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x, dtype=np.float32)).tobytes()).hexdigest()[:16]


def read(path: Path) -> tuple[np.ndarray, int]:
    data, fs = sf.read(str(path), dtype="float64", always_2d=True)
    return data, int(fs)


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    data, fs = read(path)
    if data.shape[1] == 1:
        return data[:, 0].copy(), fs
    return data.mean(axis=1), fs


def info(path: Path) -> dict:
    i = sf.info(str(path))
    return {"frames": int(i.frames), "samplerate": int(i.samplerate), "channels": int(i.channels),
            "subtype": i.subtype}


def quantise_pcm24(x: np.ndarray) -> np.ndarray:
    """Round to the 24-bit grid (no dither). Values are clipped to the PCM range."""
    return np.clip(np.rint(np.asarray(x, dtype=np.float64) * 8388608.0), -8388608, 8388607) / 8388608.0


def write(path: Path, x: np.ndarray, fs: int, subtype: str = "FLOAT") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    if subtype == "PCM_24":
        sf.write(str(path), quantise_pcm24(x), fs, subtype="PCM_24")
    elif subtype == "FLOAT":
        sf.write(str(path), x.astype(np.float32), fs, subtype="FLOAT")
    else:
        sf.write(str(path), x, fs, subtype=subtype)
