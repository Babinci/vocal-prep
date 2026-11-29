"""Model weights: never in git, never in the package. ``vocal-prep models fetch`` downloads each file from its
official upstream location, pinned to a revision, and refuses it unless its SHA-256 matches the config.

  vocal-prep models                      # status of every model in the config
  vocal-prep models fetch                # download what is missing (not the optional GPL dereverb)
  vocal-prep models fetch --with-optional
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .audio_io import sha256_file

USER_AGENT = "vocal-prep-model-fetch"


def _download(url: str, dst: Path, sha256: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=".part-", delete=False) as tmp:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while chunk := r.read(1 << 20):
                tmp.write(chunk)
                h.update(chunk)
                got += len(chunk)
                if total:
                    print(f"\r  {dst.name}: {got / 2**20:.0f} / {total / 2**20:.0f} MiB", end="", file=sys.stderr)
    print(file=sys.stderr)
    if h.hexdigest() != sha256:
        Path(tmp.name).unlink(missing_ok=True)
        raise SystemExit(f"{dst.name}: SHA-256 {h.hexdigest()} does not match the pinned {sha256}; not installed")
    Path(tmp.name).replace(dst)


def _installed(m: dict) -> bool:
    if "zip" in m:
        return Path(m["dir"]).is_dir() and Path(m["zip"]).exists() and sha256_file(Path(m["zip"])) == m["zip_sha256"]
    ok = Path(m["ckpt"]).exists() and sha256_file(Path(m["ckpt"])) == m["sha256"]
    if ok and m.get("config_sha256"):
        ok = Path(m["config"]).exists() and sha256_file(Path(m["config"])) == m["config_sha256"]
    return ok


def status(cfg: dict) -> dict[str, dict]:
    return {name: dict(installed=_installed(m), optional=bool(m.get("optional")),
                       path=m.get("dir") or m.get("ckpt"), url=m.get("url"))
            for name, m in cfg.get("models", {}).items()}


def fetch(cfg: dict, only: list[str] | None = None, with_optional: bool = False) -> dict[str, dict]:
    for name, m in cfg.get("models", {}).items():
        if only and name not in only:
            continue
        if m.get("optional") and not with_optional and not only:
            continue
        if _installed(m):
            print(f"  {name}: already installed", file=sys.stderr)
            continue
        print(f"  {name}: {m['url']}", file=sys.stderr)
        if "zip" in m:
            _download(m["url"], Path(m["zip"]), m["zip_sha256"])
            dest = Path(m["dir"]).parent
            with zipfile.ZipFile(m["zip"]) as z:
                for member in z.namelist():                  # no absolute paths or ".." inside the archive
                    if member.startswith("/") or ".." in Path(member).parts:
                        raise SystemExit(f"unsafe path in {m['zip']}: {member}")
                z.extractall(dest)
        else:
            _download(m["url"], Path(m["ckpt"]), m["sha256"])
            if m.get("config_url"):
                _download(m["config_url"], Path(m["config"]), m["config_sha256"])
    return status(cfg)
