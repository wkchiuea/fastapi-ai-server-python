from fastapi import Request
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph


def get_llm(request: Request) -> BaseChatModel:
    return request.app.state.llm


def get_agent(request: Request) -> CompiledStateGraph:
    return request.app.state.agent