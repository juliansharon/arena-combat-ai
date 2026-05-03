"""
FastAPI server that streams fight events to a browser via Server-Sent Events.

Why SSE not WebSocket: we only need server -> browser. SSE is one HTTP
request, no upgrade dance, plays nice with curl for debugging.

Why a thread + queue bridge: fight_events() is a SYNC generator that
calls Ollama (which blocks). FastAPI handlers are async. We run the
generator in a worker thread and pipe events through a queue so the
async handler can yield them as they arrive.
"""

import asyncio
import json
import queue
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from fight import fight_events
from agent import register_style
from character_builder import QUESTIONS, build_character, CUSTOM_STYLE


app = FastAPI()
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


VALID_STYLES = {"brawler", "ninja", "tank", CUSTOM_STYLE}


@app.get("/api/styles")
async def list_styles():
    return {"styles": sorted(VALID_STYLES)}


@app.get("/api/character-questions")
async def character_questions():
    """Frontend pulls this to render the custom-character form."""
    return {"questions": QUESTIONS}


class CharacterPayload(BaseModel):
    name: str
    answers: dict[str, str]


@app.post("/api/build-character")
async def build_character_endpoint(payload: CharacterPayload):
    """Compose + ingest a custom manual from the user's answers.
    Registers the personality with the agent so the next fight uses it."""
    result = build_character(payload.name, payload.answers)
    register_style(result["style"], result["description"])
    return result


@app.get("/api/fight")
async def stream_fight(a: str = "brawler", b: str = "brawler"):
    """SSE endpoint. Each fight event becomes one `data: ...\\n\\n` frame.
    Query params: a=<style>&b=<style> e.g. /api/fight?a=brawler&b=ninja
    """
    if a not in VALID_STYLES or b not in VALID_STYLES:
        return {"error": f"invalid style. allowed: {sorted(VALID_STYLES)}"}

    q: queue.Queue = queue.Queue()
    SENTINEL = object()

    def producer():
        try:
            for ev in fight_events(style_a=a, style_b=b):
                q.put(ev)
        except Exception as e:
            q.put({"type": "error", "message": str(e)})
        finally:
            q.put(SENTINEL)

    threading.Thread(target=producer, daemon=True).start()

    async def event_stream():
        loop = asyncio.get_event_loop()
        while True:
            ev = await loop.run_in_executor(None, q.get)
            if ev is SENTINEL:
                break
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
