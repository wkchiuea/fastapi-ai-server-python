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


def _build_gguf_llm(temperature: float):
    """Load a single .gguf file via llama.cpp (e.g. wget from Hugging Face)."""
    from langchain_community.chat_models.llamacpp import ChatLlamaCpp

    raw = os.getenv("GGUF_MODEL_PATH")
    if not raw:
        raise RuntimeError(
            "CHAT_PROVIDER=gguf requires GGUF_MODEL_PATH pointing to a .gguf file "
            "(see .env.example for wget instructions)."
        )
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError(f"GGUF_MODEL_PATH is not a file: {path}")

    n_ctx = int(os.getenv("GGUF_N_CTX", "4096"))
    max_tokens = int(os.getenv("GGUF_MAX_TOKENS", "512"))
    n_gpu_layers_raw = os.getenv("GGUF_N_GPU_LAYERS")
    n_gpu_layers: int | None
    if n_gpu_layers_raw is None or n_gpu_layers_raw.strip() == "":
        n_gpu_layers = None
    else:
        n_gpu_layers = int(n_gpu_layers_raw)
    n_threads_raw = os.getenv("GGUF_N_THREADS")
    n_threads = int(n_threads_raw) if n_threads_raw else None
    verbose = os.getenv("GGUF_VERBOSE", "false").lower() in ("1", "true", "yes")

    logger.info("Loading GGUF via llama.cpp: %s (n_ctx=%s)", path, n_ctx)
    return ChatLlamaCpp(
        model_path=str(path),
        temperature=temperature,
        max_tokens=max_tokens,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        verbose=verbose,
        streaming=True,
    )


def _build_google_llm(temperature: float):
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "CHAT_PROVIDER=google requires GOOGLE_API_KEY or GEMINI_API_KEY in the environment "
            "(e.g. in .env). Or set CHAT_PROVIDER=local to use the Hugging Face model."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_GENAI_MODEL", "gemini-2.0-flash"),
        temperature=temperature,
        google_api_key=key,
    )


def _build_anthropic_llm(temperature: float):
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "CHAT_PROVIDER=anthropic requires ANTHROPIC_API_KEY. "
            "Or set CHAT_PROVIDER=local for the Hugging Face pipeline."
        )
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        temperature=temperature,
    )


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
    # Default to local so a fresh clone works without cloud API keys; use CHAT_PROVIDER=google etc. otherwise.
    provider = os.getenv("CHAT_PROVIDER", "local").lower()
    temperature = float(os.getenv("CHAT_TEMPERATURE", "0.7"))

    if provider in ("gguf", "llamacpp"):
        return _build_gguf_llm(temperature)

    if provider in ("local", "huggingface", "hf"):
        return _build_local_phi_pipeline_llm(temperature)

    if provider == "google":
        return _build_google_llm(temperature)

    if provider == "anthropic":
        return _build_anthropic_llm(temperature)

    if provider == "poe":
        return _build_poe_llm(temperature)

    raise ValueError(
        f"Unsupported CHAT_PROVIDER={provider!r}. "
        "Use 'google', 'anthropic', 'local' (transformers), or 'gguf' (llama.cpp .gguf)."
    )
