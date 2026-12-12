#!/usr/bin/env python3
"""Download GSFixer-related Hugging Face checkpoints into ./checkpoints/.

Default layout matches OptimizationParams in
thirdparty/gaussian_splatting/arguments/__init__.py.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_MODELS = {
    "GSFixer": "flow666/GSFixer",
    "CogVideoX-5b-I2V": "zai-org/CogVideoX-5b-I2V",
    "VGGT-1B": "facebook/VGGT-1B",
    "dinov2-with-registers-large": "facebook/dinov2-with-registers-large",
    "blip2-opt-2.7b": "Salesforce/blip2-opt-2.7b",
}


def download_one(repo_id: str, local_dir: Path, token: str | None) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {repo_id} -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        token=token,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GSFixer-related HF checkpoints")
    parser.add_argument(
        "--checkpoints_dir",
        type=str,
        default="./checkpoints",
        help="Root directory for checkpoints (default: ./checkpoints)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(DEFAULT_MODELS.keys()),
        default=None,
        help="Download only selected model folders (default: all)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional Hugging Face token (or set HF_TOKEN / HUGGING_FACE_HUB_TOKEN)",
    )
    args = parser.parse_args()

    root = Path(args.checkpoints_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    selected = args.only or list(DEFAULT_MODELS.keys())
    for name in selected:
        download_one(DEFAULT_MODELS[name], root / name, token)

    vggt_pt = root / "VGGT-1B" / "model.pt"
    if not vggt_pt.is_file():
        print(
            f"[warn] Expected file missing: {vggt_pt}. "
            "Check the VGGT-1B download contents."
        )
    print("[done] Checkpoint download finished.")


if __name__ == "__main__":
    main()
