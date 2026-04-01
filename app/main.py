from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()

from app.chat.chat import router as chat_router
from app.diagnostics import router as diagnostics_router
from app.llm import build_chat_model
from app.agent import build_agent

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.llm = build_chat_model()
    app.state.agent = build_agent(app.state.llm)
    yield


app = FastAPI(lifespan=lifespan)

app.include_router(chat_router)
app.include_router(diagnostics_router)

@app.get("/")
async def read_root():
    return {"message": "Hello, World!"}
