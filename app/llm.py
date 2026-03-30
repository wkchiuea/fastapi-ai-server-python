"""Build the LangChain chat model once at process startup (see main.py lifespan)."""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Project root (parent of `app/`), so HF_LOCAL_MODEL_ID=models/Phi-4 works no matter the process cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent

_DEFAULT_HF_LOCAL_DIR = "models/Phi-4-mini-instruct"


def _user_intended_filesystem_model_ref(raw: str) -> bool:
    s = raw.strip()
    if not s:
        return False
    if s.startswith("~"):
        return True
    if Path(s).is_absolute():
        return True
    return s.startswith(("./", "../", "models/"))


def _resolve_hf_local_model_dir(raw: str) -> Path | None:
    """Return absolute path to a snapshot directory, or None to use ``raw`` as a Hub model id."""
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


def _local_model_destination_path(raw: str) -> Path:
    """Where a filesystem ``HF_LOCAL_MODEL_ID`` should live (used for auto-download)."""
    p = Path(raw.strip()).expanduser()
    if p.is_absolute():
        return p.resolve()
    if raw.strip().startswith(("./", "../")):
        return (Path.cwd() / p).resolve()
    return (_REPO_ROOT / raw).resolve()


def _snapshot_token_for_hub() -> bool | str:
    """Same semantics as ``scripts/download_hf_model.py`` (env + ``huggingface-cli login``)."""
    from huggingface_hub import get_token

    explicit = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or os.environ.get("HF_KEY")
    )
    if explicit:
        return explicit
    if get_token():
        return True
    return False


def _ensure_hf_snapshot_on_disk(raw: str) -> Path:
    """If the local folder is missing, ``snapshot_download`` into :func:`_local_model_destination_path`."""
    from huggingface_hub import snapshot_download

    auto = os.getenv("HF_AUTO_DOWNLOAD", "true").lower() in ("1", "true", "yes")
    if not auto:
        raise RuntimeError(
            f"No model directory for HF_LOCAL_MODEL_ID={raw!r}. "
            "Set HF_AUTO_DOWNLOAD=true or run scripts/download_hf_model.py."
        )

    dest = _local_model_destination_path(raw)
    repo_id = os.getenv("HF_LOCAL_REPO_ID", "microsoft/Phi-4-mini-instruct")
    max_workers = max(1, int(os.getenv("HF_SNAPSHOT_MAX_WORKERS", "4")))
    token = _snapshot_token_for_hub()

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.warning(
        "No snapshot at %s — downloading %r from Hugging Face (first start can take a long time).",
        dest,
        repo_id,
    )
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        token=token,
        max_workers=max_workers,
        etag_timeout=30.0,
    )
    if not dest.is_dir():
        raise RuntimeError(f"Download finished but path is not a directory: {dest}")
    return dest


def _build_local_phi_pipeline_llm(temperature: float):
    """Local transformers pipeline + ChatHuggingFace; defaults to ``models/Phi-4`` under the repo."""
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
    if local_snapshot is not None:
        model_id = str(local_snapshot)
        logger.info(
            "Loading Hugging Face model from disk %s (no Hub download).",
            local_snapshot,
        )
    elif _user_intended_filesystem_model_ref(raw):
        local_snapshot = _ensure_hf_snapshot_on_disk(raw)
        model_id = str(local_snapshot)
        logger.info(
            "Loading Hugging Face model from disk %s (after ensure-download).",
            local_snapshot,
        )
    else:
        model_id = raw
        logger.warning(
            "Loading Hugging Face model %r via Hub (will download/cache). "
            "For an offline folder set HF_LOCAL_MODEL_ID=models/Phi-4 after running the download script.",
            raw,
        )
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
        streaming=False,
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

    if provider == "anthropic":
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

    raise ValueError(
        f"Unsupported CHAT_PROVIDER={provider!r}. "
        "Use 'google', 'anthropic', 'local' (transformers), or 'gguf' (llama.cpp .gguf)."
    )
