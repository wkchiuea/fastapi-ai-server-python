"""Build the LangChain chat model once at process startup (see main.py lifespan)."""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Project root (parent of `app/`), so HF_LOCAL_MODEL_ID=models/Phi-4 works no matter the process cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent

_DEFAULT_HF_LOCAL_DIR = "models/Phi-4-mini-instruct"


def _resolve_hf_local_model_dir(raw: str) -> Path | None:
    """Return absolute path to a snapshot directory, or ``None`` if not found."""
    expanded = Path(raw).expanduser()
    candidates = [
        expanded,
        _REPO_ROOT / raw,
        Path.cwd() / raw,
    ]
    seen: set[Path] = set()
    for c in candidates:
        try:
            resolved = c.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_dir():
            return resolved
    return None


def _build_local_phi_pipeline_llm(temperature: float):
    """Load a Hugging Face snapshot only from an existing directory (``HF_LOCAL_MODEL_ID``)."""
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

    raw = os.getenv("HF_LOCAL_MODEL_ID", _DEFAULT_HF_LOCAL_DIR)
    task = os.getenv("HF_LOCAL_TASK", "text-generation")
    device_map = os.getenv("HF_DEVICE_MAP", "auto")
    max_new_tokens = int(os.getenv("HF_MAX_NEW_TOKENS", "512"))
    do_sample = os.getenv("HF_DO_SAMPLE", "true").lower() in ("1", "true", "yes",)

    pipeline_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        pipeline_kwargs["temperature"] = temperature

    local_snapshot = _resolve_hf_local_model_dir(raw)
    if local_snapshot is None:
        raise RuntimeError(
            f"No local model directory found for HF_LOCAL_MODEL_ID={raw!r}. "
            "Set HF_LOCAL_MODEL_ID to a folder containing the snapshot (checked relative to the project "
            f"root {_REPO_ROOT}, then cwd). "
            "Download first, e.g.: python scripts/download_hf_model.py --dest models/Phi-4-mini-instruct"
        )

    model_id = str(local_snapshot)
    logger.info("Loading Hugging Face model from disk %s.", local_snapshot)
    hf = HuggingFacePipeline.from_model_id(
        model_id=model_id,
        task=task,
        device_map=device_map or None,
        pipeline_kwargs=pipeline_kwargs,
    )
    return ChatHuggingFace(llm=hf)


def _build_poe_llm(temperature: float):
    base_url = "https://api.poe.com/v1"
    api_key = os.getenv("POE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "CHAT_PROVIDER=poe requires POE_API_KEY. "
        )

    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("POE_MODEL", "claude-3-5-sonnet"),
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )


def build_chat_model():
    provider = os.getenv("CHAT_PROVIDER", "local").lower()
    temperature = float(os.getenv("CHAT_TEMPERATURE", "0.7"))

    if provider in ("local", "huggingface", "hf"):
        return _build_local_phi_pipeline_llm(temperature)

    if provider == "poe":
        return _build_poe_llm(temperature)

    raise ValueError(
        f"Unsupported CHAT_PROVIDER={provider!r}. "
        "Use 'local' (transformers), or 'poe'."
    )
