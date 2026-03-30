from collections.abc import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from app.deps import get_llm

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    reply: str


@router.post("/simple", response_model=ChatResponse)
def simple_chat(
    body: ChatRequest,
    llm: BaseChatModel = Depends(get_llm),
):
    result = llm.invoke([HumanMessage(content=body.message)])
    return ChatResponse(reply=result.content)


def _text_slices_from_content(part: object) -> Iterator[str]:
    if isinstance(part, str) and part:
        yield part
    elif isinstance(part, list):
        for block in part:
            if isinstance(block, str):
                if block:
                    yield block
            elif isinstance(block, dict) and "text" in block:
                t = block["text"]
                if isinstance(t, str) and t:
                    yield t


def _stream_text_bytes(llm: BaseChatModel, message: str) -> Iterator[bytes]:
    """Uses ``llm.stream()`` so local ``HuggingFacePipeline`` / ``ChatHuggingFace`` works.

    ``llm.astream()`` is for API-backed HF endpoints (TGI / Hub inference), not in-process pipelines.
    """
    for chunk in llm.stream([HumanMessage(content=message)]):
        for text in _text_slices_from_content(getattr(chunk, "content", None)):
            yield text.encode("utf-8")


@router.post("/stream")
def stream_chat(
    body: ChatRequest,
    llm: BaseChatModel = Depends(get_llm),
):
    return StreamingResponse(
        _stream_text_bytes(llm, body.message),
        media_type="text/plain; charset=utf-8",
    )