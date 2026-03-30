from fastapi import Request
from langchain_core.language_models.chat_models import BaseChatModel


def get_llm(request: Request) -> BaseChatModel:
    return request.app.state.llm
