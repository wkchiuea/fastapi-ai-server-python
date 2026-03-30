#!/usr/bin/env python3
"""Download a Hugging Face repo into a folder, then load it via HF_LOCAL_MODEL_ID (no download at server startup).

Example:

    .venv/bin/python scripts/download_hf_model.py --repo microsoft/Phi-4-mini-instruct --dest models/Phi-4

Default server config uses ``HF_LOCAL_MODEL_ID=models/Phi-4`` (under project root). You can rely on that
and skip changing `.env` after download.

Optional — avoid any Hub access when the app starts (must use a complete local_dir):

    HF_HUB_OFFLINE=1

Auth (same permissions on the Hub — **login does not speed up slow networks**):

1. **Recommended for interactive dev:** run once ``huggingface-cli login`` (stores a token under
   ``~/.cache/huggingface/``). This script uses that token when no env var is set.
2. **Or** set in ``.env``: ``HF_TOKEN``, ``HUGGINGFACE_HUB_TOKEN``, or ``HF_KEY`` (overrides login).

The script loads `.env` from the project root first, then applies the rules above.

CLI equivalent:

    huggingface-cli download microsoft/Phi-4-mini-instruct --local-dir models/Phi-4

Why it can look "stuck" (token does not make the network faster):

- Weights are large (multi‑GB). One LFS file may download slowly; the bar can sit on one
  percentage for many minutes.
- Token only fixes auth (401 / gated repos). Slow VPN, proxy, DNS, or IPv6 issues are separate.
- Too many parallel downloads sometimes hangs flaky networks — try ``--max-workers 1``.
- Verbose Hub logs: ``--verbose``. Optional faster transfers: ``pip install hf_transfer`` and
  ``HF_HUB_ENABLE_HF_TRANSFER=1`` in the environment (disable if the end of the download crawls).
- If downloads never start, try ``HF_HUB_DISABLE_IPV6=1`` or check firewall / corporate proxy.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import get_token, snapshot_download

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_snapshot_token() -> tuple[bool | str, str]:
    """Return (token argument for snapshot_download, human-readable auth label)."""
    env_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or os.environ.get("HF_KEY")
    )
    if env_token:
        return env_token, "authenticated (HF_TOKEN / HUGGINGFACE_HUB_TOKEN / HF_KEY from env or .env)"
    if get_token():
        return (
            True,
            "authenticated (token from `huggingface-cli login` or HF cache)",
        )
    return False, "anonymous (public repos only — run `huggingface-cli login` for gated models)"


def main() -> None:
    load_dotenv(_PROJECT_ROOT / ".env")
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
        default=Path("models") / "Phi-4",
        help="Target directory (default: models/Phi-4; matches server HF_LOCAL_MODEL_ID)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        metavar="N",
        help="Parallel file downloads (default 4). Use 1 if the download hangs mid-run.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Log huggingface_hub HTTP/cache activity (debugging slow or stuck downloads).",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(levelname)s %(name)s: %(message)s",
            stream=sys.stderr,
        )
        logging.getLogger("huggingface_hub").setLevel(logging.DEBUG)
        # Hugging Face client stack
        logging.getLogger("httpx").setLevel(logging.DEBUG)

    dest = args.dest.expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    token, auth = _resolve_snapshot_token()

    print(f"Downloading {args.repo!r} into {dest} ({auth}) …", flush=True)
    print(
        "Large models can sit on one progress % for a long time; use --verbose if unsure.\n",
        flush=True,
    )

    out = snapshot_download(
        repo_id=args.repo,
        local_dir=str(dest),
        token=token,  # str = explicit; True = use login/cache; False = no token
        max_workers=max(1, args.max_workers),
        etag_timeout=30.0,
    )
    print("Finished.")
    print(f"Set in .env (use the absolute path):\n  HF_LOCAL_MODEL_ID={out}")


if __name__ == "__main__":
    main()
