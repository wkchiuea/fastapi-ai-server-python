#!/usr/bin/env python3
"""Download a Hugging Face repo into a folder, then load it via HF_LOCAL_MODEL_ID (no download at server startup).

Example:

    .venv/bin/python scripts/download_hf_model.py --dest models/Phi-4-mini-instruct

Put the printed absolute path into `.env`:

    HF_LOCAL_MODEL_ID=/full/path/to/models/Phi-4-mini-instruct

Optional — avoid any Hub access when the app starts (must use a complete local_dir):

    HF_HUB_OFFLINE=1

CLI equivalent:

    huggingface-cli download microsoft/Phi-4-mini-instruct --local-dir models/Phi-4-mini-instruct
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a Hub model into a directory for offline loading.",
    )
    parser.add_argument(
        "--repo",
        default="microsoft/Phi-4-mini-instruct",
        help="Hugging Face repo id",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("models") / "Phi-4-mini-instruct",
        help="Target directory (created if missing)",
    )
    args = parser.parse_args()

    dest = args.dest.expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    print(f"Downloading {args.repo!r} into {dest} …")
    out = snapshot_download(
        repo_id=args.repo,
        local_dir=str(dest),
        token=token,
    )
    print("Finished.")
    print(f"Set in .env (use the absolute path):\n  HF_LOCAL_MODEL_ID={out}")


if __name__ == "__main__":
    main()
