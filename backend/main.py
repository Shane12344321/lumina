import os
import time
import asyncio
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from services.clip import embed_image, cosine_similarity, embed_text
from services.storage import upload_frame, store_frame_record, get_latest_frame
from services.search import search_frames
from services.vision import ask_claude_about_frames

import logging
logging.basicConfig(level=logging.INFO)

# Track the last stored embedding for deduplication
_last_embedding: list[float] | None = None
DEDUP_THRESHOLD = 0.95

# Shared frame buffer for live feed
_latest_display_frame: bytes | None = None
_frame_version = 0
_frame_condition = asyncio.Condition()

# Voice channel — connected WebSocket clients (phone + laptop)
_voice_clients: set[WebSocket] = set()
_voice_lock = asyncio.Lock()

# Hazard detection
HAZARD_KEYWORDS = ["fire", "smoke"]
HAZARD_EMBEDDINGS = []
HAZARD_THRESHOLD = 0.27
HAZARD_COOLDOWN = 15
_last_hazard_alert_time = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global HAZARD_EMBEDDINGS
    print("Lumina backend ready — Loading hazard embeddings...")
    for keyword in HAZARD_KEYWORDS:
        HAZARD_EMBEDDINGS.append((keyword, embed_text(keyword)))
    print("Lumina backend ready — CLIP model loaded.")
    yield


app = FastAPI(title="Lumina", lifespan=lifespan)

# Serve the storage folder over HTTP so the frontend can load images
STORAGE_DIR = Path(__file__).resolve().parent / "storage" / "frames"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/storage/frames", StaticFiles(directory=str(STORAGE_DIR)), name="frames")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Health Check ---

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "lumina"}


# --- Frame Ingestion ---

@app.post("/api/frames", status_code=201)
async def ingest_frame(file: UploadFile = File(...)):
    global _last_embedding, _latest_display_frame, _frame_version, _last_hazard_alert_time

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    # Drop pitch-black frames (camera blocked / loading)
    import io
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("L")
        if img.getextrema()[1] < 15:
            return {"status": "skipped", "reason": "black_frame"}
    except Exception:
        pass

    # Also push to live feed
    _latest_display_frame = image_bytes
    async with _frame_condition:
        _frame_version += 1
        _frame_condition.notify_all()

    # Embed the frame with CLIP
    embedding = embed_image(image_bytes)

    # Deduplication: skip if scene hasn't changed
    if _last_embedding is not None:
        sim = cosine_similarity(embedding, _last_embedding)
        if sim > DEDUP_THRESHOLD:
            return {"status": "skipped", "reason": "duplicate", "similarity": sim}

    # Upload image to Supabase Storage
    image_url, timestamp = upload_frame(image_bytes)

    # --- Hazard Detection (Fire/Smoke) ---
    if HAZARD_EMBEDDINGS:
        for name, haz_emb in HAZARD_EMBEDDINGS:
            score = cosine_similarity(embedding, haz_emb)
            if score > HAZARD_THRESHOLD:
                logging.warning(f"Hazard Alert! {name.upper()} detected with similarity {score:.3f}")
                current_time = time.time()
                if current_time - _last_hazard_alert_time > HAZARD_COOLDOWN:
                    _last_hazard_alert_time = current_time
                    asyncio.create_task(_broadcast_voice({
                        "type": "answer",
                        "answer": f"Warning! I see {name} nearby. Please be careful.",
                        "best_frame": {"image_url": image_url, "timestamp": timestamp},
                        "all_frames": []
                    }))
                break

    # Store frame record with embedding in pgvector
    record = store_frame_record(image_url, embedding, timestamp)

    _last_embedding = embedding

    return {"status": "stored", "frame_id": record["id"], "image_url": image_url}


# --- Display-only frame (no CLIP, just update live feed) ---

@app.post("/api/frames/display", status_code=204)
async def display_frame(file: UploadFile = File(...)):
    global _latest_display_frame, _frame_version
    image_bytes = await file.read()
    if not image_bytes:
        return
    _latest_display_frame = image_bytes
    async with _frame_condition:
        _frame_version += 1
        _frame_condition.notify_all()


# --- Live frame (raw JPEG, polled by frontend) ---

@app.get("/api/frames/live")
def live_frame():
    """Return the latest display frame as raw JPEG bytes."""
    if _latest_display_frame is None:
        raise HTTPException(status_code=404, detail="No frames yet")
    return Response(content=_latest_display_frame, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


# --- Latest Frame (for live feed polling) ---

@app.get("/api/frames/latest")
def latest_frame():
    frame = get_latest_frame()
    if not frame:
        raise HTTPException(status_code=404, detail="No frames captured yet")
    return frame


# --- Search ---

class SearchRequest(BaseModel):
    query: str
    match_count: int = 5


@app.post("/api/search")
def search(req: SearchRequest):
    results = search_frames(req.query, match_count=req.match_count)
    return {"results": results}


# --- Ask (the main RAG endpoint) ---

class AskRequest(BaseModel):
    question: str


@app.post("/api/ask")
async def ask(req: AskRequest):
    # search_frames is synchronous (CLIP embed + Supabase RPC) — run in thread pool
    # so it doesn't block the event loop and freeze the live video feed
    frames = await asyncio.to_thread(search_frames, req.question, match_count=5)
    result = await ask_claude_about_frames(req.question, frames)
    return result


# --- Text-to-Speech (edge-tts, free neural voices) ---

class TTSRequest(BaseModel):
    text: str


@app.post("/api/tts")
async def tts(req: TTSRequest):
    import edge_tts
    communicate = edge_tts.Communicate(req.text, voice="en-US-AndrewNeural", rate="+5%")

    async def generate():
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                yield chunk["data"]

    return StreamingResponse(
        generate(),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store"},
    )


# --- Manual reset: wipe all frames from storage + database ---

@app.delete("/api/reset")
def reset_all():
    """
    Wipe every stored frame from ChromaDB and disk.
    Resets the in-memory dedup state too.
    """
    global _last_embedding
    from services.storage import reset_memory

    result = reset_memory()

    # Reset in-memory dedup cache
    _last_embedding = None

    return {
        "status": "reset",
        "deleted_embeddings": result["deleted_embeddings"],
        "deleted_files": result["deleted_files"],
    }


# --- Debug: inspect database state ---

@app.get("/api/debug")
def debug():
    from services.storage import get_client
    client = get_client()
    result = client.table("frames").select("id, timestamp, image_url, embedding").order("timestamp", desc=True).execute()
    frames = result.data or []
    total = len(frames)
    with_embedding = sum(1 for f in frames if f.get("embedding") is not None)
    previews = []
    for f in frames[:3]:
        emb = f.get("embedding")
        if emb is not None:
            emb_preview = emb[:60] + "..." if isinstance(emb, str) else str(emb[:4]) + f"... ({len(emb)} dims)"
        else:
            emb_preview = None
        previews.append({"id": f["id"], "timestamp": f["timestamp"], "image_url": f["image_url"], "embedding_preview": emb_preview})
    return {"total_frames": total, "frames_with_embedding": with_embedding, "recent_frames": previews}


# --- Voice channel helpers ---

async def _broadcast_voice(msg: dict, exclude: WebSocket | None = None):
    """Send a JSON message to all connected voice clients, optionally skipping one."""
    async with _voice_lock:
        clients = list(_voice_clients)
    dead = []
    for ws in clients:
        if ws is exclude:
            continue
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    if dead:
        async with _voice_lock:
            for ws in dead:
                _voice_clients.discard(ws)


async def _process_voice_question(question: str):
    """Run the full ask pipeline and broadcast results to all voice clients."""
    await _broadcast_voice({"type": "thinking"})
    try:
        frames = await asyncio.to_thread(search_frames, question, match_count=5)
        result = await ask_claude_about_frames(question, frames)
        await _broadcast_voice({
            "type": "answer",
            "answer": result["answer"],
            "best_frame": result.get("best_frame"),
            "all_frames": result.get("all_frames", []),
        })
    except Exception as exc:
        logging.error("Voice question processing failed: %s", exc)
        await _broadcast_voice({
            "type": "answer",
            "answer": "I had trouble accessing my memory right now.",
            "best_frame": None,
            "all_frames": [],
        })


# --- Voice WebSocket (phone → backend → laptop) ---

@app.websocket("/ws/voice")
async def voice_channel(ws: WebSocket):
    """
    Multiplex voice events between the phone and the laptop.
    Phone sends:  {"type": "interim", "text": "..."}  — live transcription updates
                  {"type": "question", "text": "..."}  — final query, triggers processing
    Backend sends to laptop: "interim", "question", "thinking", "answer"
    """
    await ws.accept()
    async with _voice_lock:
        _voice_clients.add(ws)
    try:
        while True:
            msg = await ws.receive_json()
            msg_type = msg.get("type")
            if msg_type == "interim":
                # Relay live transcript to all other clients (i.e. the laptop)
                await _broadcast_voice({"type": "interim", "text": msg.get("text", "")}, exclude=ws)
            elif msg_type == "question":
                question = msg.get("text", "").strip()
                if question:
                    # Relay the finalized question, then kick off processing
                    await _broadcast_voice({"type": "question", "text": question}, exclude=ws)
                    asyncio.create_task(_process_voice_question(question))
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        async with _voice_lock:
            _voice_clients.discard(ws)


# --- Live Feed WebSocket ---

@app.websocket("/ws/feed")
async def feed_source(ws: WebSocket):
    """Phone connects here and sends JPEG frames as binary for live display."""
    global _latest_display_frame, _frame_version
    await ws.accept()
    try:
        while True:
            data = await ws.receive_bytes()
            _latest_display_frame = data
            async with _frame_condition:
                _frame_version += 1
                _frame_condition.notify_all()
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/view")
async def feed_viewer(ws: WebSocket):
    """Frontend connects here to receive live JPEG frames. Always sends latest, drops stale."""
    await ws.accept()
    last_sent = None
    try:
        while True:
            frame = _latest_display_frame
            if frame is not None and frame is not last_sent:
                await ws.send_bytes(frame)
                last_sent = frame
            await asyncio.sleep(0.016)
    except (WebSocketDisconnect, Exception):
        pass


# --- Serve capture page ---

CAPTURE_DIR = Path(__file__).resolve().parent.parent / "capture"


@app.get("/capture")
def serve_capture():
    return FileResponse(CAPTURE_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
