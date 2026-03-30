from fastapi import APIRouter, Depends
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


@router.post("/stream", response_model=ChatResponse)
def stream_chat(
    body: ChatRequest,
    llm: BaseChatModel = Depends(get_llm),
):
    result = llm.stream([HumanMessage(content=body.message)])
    return ChatResponse(reply=result.content)