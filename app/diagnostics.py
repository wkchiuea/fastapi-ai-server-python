"""Runtime introspection for local inference (CPU vs Apple GPU / MPS / Metal)."""

import os
from typing import Any

from fastapi import APIRouter, Request
from langchain_core.language_models.chat_models import BaseChatModel

router = APIRouter(tags=["diagnostics"])


def _torch_context() -> dict[str, Any]:
    try:
        import torch

        return {
            "torch_installed": True,
            "torch_version": torch.__version__,
            "mps_available": torch.backends.mps.is_available(),
            "mps_built": torch.backends.mps.is_built(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count()
            if torch.cuda.is_available()
            else 0,
        }
    except ImportError:
        return {"torch_installed": False}


def _summarize_hf_device(model: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if model is None:
        return out
    device_map = getattr(model, "hf_device_map", None)
    if device_map is not None:
        out["hf_device_map"] = device_map
    try:
        p = next(model.parameters(), None)
        if p is not None:
            out["first_parameter_device"] = str(p.device)
    except Exception:
        pass
    return out


def inference_device_payload(llm: BaseChatModel) -> dict[str, Any]:
    """Build a JSON-serializable report for the chat model mounted on ``app.state.llm``."""
    provider = os.getenv("CHAT_PROVIDER", "local").lower()
    payload: dict[str, Any] = {
        "chat_provider_env": provider,
        "llm_class": type(llm).__name__,
        "env_hf_device_map": os.getenv("HF_DEVICE_MAP"),
        "torch": _torch_context(),
        "local_inference": None,
        "remote_inference": None,
    }

    # Hugging Face transformers pipeline (ChatHuggingFace → HuggingFacePipeline)
    try:
        from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

        if isinstance(llm, ChatHuggingFace):
            base = llm.llm
            if isinstance(base, HuggingFacePipeline) and base.pipeline is not None:
                pipe = base.pipeline
                model = getattr(pipe, "model", None)
                pipe_device = getattr(pipe, "device", None)
                summary = _summarize_hf_device(model)
                if pipe_device is not None:
                    summary["pipeline_device"] = (
                        str(pipe_device)
                        if not hasattr(pipe_device, "type")
                        else f"{pipe_device.type}:{getattr(pipe_device, 'index', '')}".rstrip(":")
                    )
                payload["local_inference"] = {
                    "backend": "transformers_pipeline",
                    "model_path_or_id": getattr(base, "model_id", None),
                    "details": summary,
                }
                # Coarse hint for M2 / Mac
                fp = summary.get("first_parameter_device", "")
                if "mps" in fp.lower():
                    payload["local_inference"]["likely_mac_accelerator"] = "mps (Apple GPU via PyTorch)"
                elif fp and "cuda" not in fp.lower():
                    payload["local_inference"]["likely_mac_accelerator"] = "cpu (or device string not mps/cuda)"
            else:
                payload["local_inference"] = {
                    "backend": "huggingface_chat",
                    "note": "Underlying llm is not a HuggingFacePipeline; device details not extracted.",
                    "underlying_llm_class": type(base).__name__,
                }
    except ImportError:
        pass

    # llama.cpp (GGUF)
    try:
        from langchain_community.chat_models.llamacpp import ChatLlamaCpp

        if isinstance(llm, ChatLlamaCpp):
            n_gpu = llm.n_gpu_layers
            payload["local_inference"] = {
                "backend": "llama_cpp",
                "n_gpu_layers": n_gpu,
                "n_threads": llm.n_threads,
                "note": "On Apple Silicon with a Metal build, n_gpu_layers > 0 typically offloads to GPU; "
                "0 or None is usually CPU-only (depends on llama-cpp-python build).",
            }
    except ImportError:
        pass

    try:
        from langchain_anthropic import ChatAnthropic
        from langchain_google_genai import ChatGoogleGenerativeAI

        if isinstance(llm, (ChatGoogleGenerativeAI, ChatAnthropic)):
            payload["remote_inference"] = {
                "where": "vendor_cloud",
                "message": "Inference runs on the provider's hardware, not this Mac.",
            }
            payload["local_inference"] = None
    except ImportError:
        pass

    return payload


@router.get("/inference/device")
def get_inference_device(request: Request) -> dict[str, Any]:
    llm: BaseChatModel = request.app.state.llm
    return inference_device_payload(llm)
