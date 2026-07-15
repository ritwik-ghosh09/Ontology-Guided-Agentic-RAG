"""
FastAPI application: HTTP + WebSocket endpoints for the multi-agent RAG system.

- POST /api/chat: submit query, run workflow, stream results over WebSocket
- WS /ws/{session_id}: real-time todo/progress updates
- GET/POST /api/config: LLM configuration
- Static files: serves frontend/
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.models import ChatRequest, ConfigRequest, ConfigResponse
from agents.state import AgentState
from agents.workflow import app as agent_workflow

logger = logging.getLogger(__name__)

fastapi_app = FastAPI(title="DTA RAG Multi-Agent", version="1.0.0")

# ── WebSocket connection manager ──────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self.active: dict[str, WebSocket] = {}

    async def connect(self, session_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active[session_id] = websocket

    def disconnect(self, session_id: str):
        self.active.pop(session_id, None)

    async def send(self, session_id: str, data: dict):
        ws = self.active.get(session_id)
        if ws:
            await ws.send_json(data)


manager = ConnectionManager()

# ── Config state ──────────────────────────────────────────────────────────

_config = {
    "llm_model": os.environ.get("LLM_MODEL", "qwen2.5:7b"),
    "ollama_host": os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
    "temperature": 0.3,
}


@fastapi_app.get("/api/config", response_model=ConfigResponse)
async def get_config():
    return ConfigResponse(**_config)


@fastapi_app.post("/api/config", response_model=ConfigResponse)
async def update_config(req: ConfigRequest):
    if req.llm_model is not None:
        _config["llm_model"] = req.llm_model
        os.environ["LLM_MODEL"] = req.llm_model
    if req.ollama_host is not None:
        _config["ollama_host"] = req.ollama_host
        os.environ["OLLAMA_HOST"] = req.ollama_host
    if req.temperature is not None:
        _config["temperature"] = req.temperature
    return ConfigResponse(**_config)


# ── WebSocket endpoint ────────────────────────────────────────────────────

@fastapi_app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await manager.connect(session_id, websocket)
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            if msg.get("type") == "query":
                query = msg.get("query", "")
                if query:
                    asyncio.create_task(
                        _run_workflow(session_id, query)
                    )
    except WebSocketDisconnect:
        manager.disconnect(session_id)


async def _run_workflow(session_id: str, query: str):
    """Run the agent workflow and stream messages to the WebSocket client."""
    initial_state: AgentState = {
        "query": query,
        "todos": [],
        "current_todo_idx": 0,
        "graph_results": [],
        "vector_results": [],
        "reflection_log": [],
        "retry_count": 0,
        "final_response": "",
        "references": [],
        "messages": [],
        "is_cross_domain": False,
    }

    try:
        # Run workflow in thread pool (it uses sync LLM calls)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, lambda: agent_workflow.invoke(initial_state)
        )

        # Stream all accumulated messages to the client
        for msg in result.get("messages", []):
            await manager.send(session_id, msg)

    except Exception as e:
        logger.exception("Workflow error")
        await manager.send(session_id, {
            "type": "error",
            "message": str(e),
        })


# ── REST chat endpoint (non-streaming alternative) ────────────────────────

@fastapi_app.post("/api/chat")
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    initial_state: AgentState = {
        "query": req.query,
        "todos": [],
        "current_todo_idx": 0,
        "graph_results": [],
        "vector_results": [],
        "reflection_log": [],
        "retry_count": 0,
        "final_response": "",
        "references": [],
        "messages": [],
        "is_cross_domain": False,
    }

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, lambda: agent_workflow.invoke(initial_state)
    )

    return {
        "session_id": session_id,
        "response": result.get("final_response", ""),
        "references": result.get("references", []),
        "messages": result.get("messages", []),
    }


# ── Static frontend ──────────────────────────────────────────────────────

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@fastapi_app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


# Mount static files (JS, CSS)
if FRONTEND_DIR.exists():
    fastapi_app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
