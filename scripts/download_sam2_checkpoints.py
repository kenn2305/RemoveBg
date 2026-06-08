#!/usr/bin/env python3
"""Tải checkpoint SAM 2.1."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.object_config import SAM2_CHECKPOINTS_DIR, SAM2_VARIANTS  # noqa: E402


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip] {dest.name}")
        return
    print(f"[download] {dest.name} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"[ok] {dest}")


def main() -> int:
    for variant, meta in SAM2_VARIANTS.items():
        dest = SAM2_CHECKPOINTS_DIR / meta["checkpoint"]
        try:
            download(meta["url"], dest)
        except Exception as exc:
            print(f"[fail] {variant}: {exc}")
            return 1
    print("SAM 2 checkpoints ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
