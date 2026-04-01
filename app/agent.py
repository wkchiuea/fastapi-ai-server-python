import os
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def search(query: str) -> str:
    """Search the web for information"""
    return f"I found this information: {query}"


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city"""
    return f"The weather in {city} is sunny"


def get_tools():
    return [search, get_weather]


def build_agent(llm):
    return create_agent(
        model=llm,
        tools=get_tools(),
    )

