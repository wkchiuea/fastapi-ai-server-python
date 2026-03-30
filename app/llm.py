"""Build the LangChain chat model once at process startup (see main.py lifespan)."""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _build_local_phi_pipeline_llm(temperature: float):
    """Local transformers pipeline + ChatHuggingFace (default: Phi-4-mini-instruct)."""
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

    model_id = os.getenv("HF_LOCAL_MODEL_ID", "microsoft/Phi-4-mini-instruct")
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

    local_dir = Path(model_id).expanduser()
    if local_dir.is_dir():
        logger.info(
            "Loading Hugging Face model from disk %s (pre-downloaded folder).",
            local_dir.resolve(),
        )
    else:
        logger.info(
            "Loading Hugging Face model %r via Hub (weights may download on first use; can be slow). "
            "Pre-download with: python scripts/download_hf_model.py --dest models/Phi-4-mini-instruct",
            model_id,
        )
    hf = HuggingFacePipeline.from_model_id(
        model_id=model_id,
        task=task,
        device_map=device_map or None,
        pipeline_kwargs=pipeline_kwargs,
    )
    return ChatHuggingFace(llm=hf)


def build_chat_model():
    # Default to local so a fresh clone works without cloud API keys; use CHAT_PROVIDER=google etc. otherwise.
    provider = os.getenv("CHAT_PROVIDER", "local").lower()
    temperature = float(os.getenv("CHAT_TEMPERATURE", "0.7"))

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
        "Use 'google', 'anthropic', or 'local' (Hugging Face pipeline)."
    )
