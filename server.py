import asyncio
import json
import os
from collections import deque
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import Engine, DEFAULT_SETTINGS, BASE, load_models


class Settings(BaseModel):
    model: Literal["logreg", "mlp", "none"] = "logreg"
    threshold: float = Field(0.6, ge=0.5, le=0.95)
    fee: float = Field(1.0, ge=0, le=100)
    max_pos: int = Field(20, ge=1, le=1000)
    informed_prob: float = Field(0.15, ge=0, le=0.5)
    trend: bool = True
    fair_weight: float = Field(1.0, ge=0, le=1)
    seed: int = Field(3, ge=0, le=1000000)


class Control(BaseModel):
    action: Literal["play", "pause", "step", "reset"]
    speed: Optional[int] = Field(None, ge=1, le=50)


class State:
    def __init__(self):
        self.models = load_models()
        self.engine = Engine(DEFAULT_SETTINGS, self.models)
        self.running = False
        self.speed = 10
        self.clients = set()
        self.history = deque(maxlen=3000)


state = State()


async def broadcast(message):
    text = json.dumps(message)
    dead = []
    for ws in list(state.clients):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        state.clients.discard(ws)


async def advance():
    message = state.engine.step()
    state.history.append(message)
    await broadcast(message)


async def runner():
    while True:
        if state.running:
            await advance()
            await asyncio.sleep(1 / state.speed)
        else:
            await asyncio.sleep(0.05)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(runner())
    yield
    task.cancel()


app = FastAPI(title="Order Book Lab", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


async def restart(settings):
    try:
        state.engine = Engine(settings, state.models)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    state.history.clear()
    await broadcast({"event": "reset", "settings": state.engine.settings})


@app.get("/state")
def get_state():
    return {
        "running": state.running,
        "speed": state.speed,
        "tick": state.engine.sim.tick,
        "settings": state.engine.settings,
        "models": [name for name in state.models],
    }


@app.post("/control")
async def control(body: Control):
    if body.speed:
        state.speed = body.speed
    if body.action == "play":
        state.running = True
    elif body.action == "pause":
        state.running = False
    elif body.action == "step":
        if not state.running:
            await advance()
    elif body.action == "reset":
        state.running = False
        await restart(state.engine.settings)
    return {"running": state.running, "speed": state.speed, "tick": state.engine.sim.tick}


@app.get("/settings")
def get_settings():
    return state.engine.settings


@app.post("/settings")
async def post_settings(body: Settings):
    state.running = False
    await restart(body.model_dump())
    return state.engine.settings


@app.get("/history")
def history(n: int = 500):
    n = max(1, min(n, 3000))
    return list(state.history)[-n:]


@app.get("/experiments")
def experiments():
    with open(os.path.join(BASE, "experiments.json")) as f:
        return json.load(f)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    state.clients.add(ws)
    try:
        if state.history:
            await ws.send_text(json.dumps(state.history[-1]))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        state.clients.discard(ws)


web_dir = os.path.join(BASE, "web")
if os.path.isdir(web_dir):
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
