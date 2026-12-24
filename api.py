from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from agent import build_agent, load_agent
from config import settings
from ingestion import LOADERS
from reranker import Reranker


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)


class Citation(BaseModel):
    index: int
    source: str
    page: int
    preview: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    outcome: Literal["answered", "abstained", "blocked", "smalltalk"]
    route: str
    trace: list[dict]


@asynccontextmanager
async def lifespan(application):
    application.state.reranker = Reranker()
    application.state.agent = load_agent(application.state.reranker)
    yield


app = FastAPI(title="Enterprise Knowledge Assistant", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "index_ready": app.state.agent is not None}


@app.post("/upload")
def upload(files: list[UploadFile] = File(...)):
    documents_directory = Path(settings.documents_dir)
    documents_directory.mkdir(parents=True, exist_ok=True)
    saved_names = []
    for uploaded in files:
        safe_name = Path(uploaded.filename).name
        if Path(safe_name).suffix.lower() not in LOADERS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {safe_name}")
        (documents_directory / safe_name).write_bytes(uploaded.file.read())
        saved_names.append(safe_name)
    try:
        app.state.agent = build_agent(app.state.reranker)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    return {"indexed_files": saved_names, "chunk_count": len(app.state.agent.index.chunks)}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if app.state.agent is None:
        raise HTTPException(status_code=409, detail="No documents indexed yet")
    history = [turn.model_dump() for turn in request.history]
    return app.state.agent.ask(request.question, history)
