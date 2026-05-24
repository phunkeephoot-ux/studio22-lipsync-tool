"""
FastAPI web server for the LipSync Tool.
Serves the drag-and-drop UI and exposes generation endpoints.
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from pathlib import Path
from typing import Annotated, Optional

import uvicorn
from fastapi import (
    BackgroundTasks, FastAPI, File, Form, HTTPException,
    Request, UploadFile, WebSocket, WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio.analyzer import AudioAnalyzer
from src.audio.segmenter import AudioSegmenter
from src.lipsync.genre_profiles import GENRE_PROFILES, SONG_TYPE_LABELS
from src.lipsync.prompt_engine import PromptEngine
from src.lipsync.sequence_builder import SequenceBuilder
from src.api.higgsfield_client import HiggsfieldClient
from src.video.assembler import VideoAssembler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# App setup
# --------------------------------------------------------------------------- #

app = FastAPI(
    title="LipSync Tool — Studio 22 Phunkee Phoot",
    version="1.0.0",
)

WORK_DIR = Path(os.environ.get("WORK_DIR", "/tmp/lipsync_jobs"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

# Mount static files (UI)
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# In-memory job store  {job_id: JobState}
JOBS: dict[str, dict] = {}

# WebSocket connections per job
WS_CONNECTIONS: dict[str, list[WebSocket]] = {}


# --------------------------------------------------------------------------- #
# Helper: broadcast to WebSocket subscribers
# --------------------------------------------------------------------------- #

async def _ws_broadcast(job_id: str, data: dict) -> None:
    for ws in WS_CONNECTIONS.get(job_id, []):
        try:
            await ws.send_json(data)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Routes — UI
# --------------------------------------------------------------------------- #

@app.get("/")
async def index():
    return FileResponse(static_dir / "index.html")


# --------------------------------------------------------------------------- #
# Routes — API
# --------------------------------------------------------------------------- #

@app.get("/api/genres")
async def list_genres():
    """Return all available song types with their profiles."""
    result = []
    for key, label in SONG_TYPE_LABELS.items():
        p = GENRE_PROFILES[key]
        result.append({
            "id": key,
            "label": label,
            "bpm_range": list(p.bpm_typical),
            "singer": p.singer_not_rapper,
            "intensity": p.intensity_label(),
        })
    return result


@app.post("/api/analyze")
async def analyze_audio(
    audio: Annotated[UploadFile, File(description="Song file (mp3/wav/flac/m4a)")],
):
    """Upload a song and get BPM + duration analysis."""
    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir()

    # Save uploaded audio
    audio_path = job_dir / f"song{Path(audio.filename or '.mp3').suffix}"
    with open(audio_path, "wb") as f:
        content = await audio.read()
        f.write(content)

    try:
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(audio_path)
        return {
            "job_id": job_id,
            "bpm": round(analysis.bpm, 1),
            "bpm_confidence": round(analysis.bpm_confidence, 2),
            "duration": round(analysis.duration, 1),
            "beat_count": len(analysis.beat_times),
            "peak_count": len(analysis.dynamic_peaks),
            "audio_path": str(audio_path),  # server-side reference
        }
    except Exception as e:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate")
async def generate_video(
    background_tasks: BackgroundTasks,
    image: Annotated[UploadFile, File(description="Artist photo (jpg/png/webp)")],
    audio: Annotated[UploadFile, File(description="Song file")],
    song_type: Annotated[str, Form()],
    override_bpm: Annotated[Optional[float], Form()] = None,
):
    """
    Start a full music-video lip-sync generation job.
    Returns a job_id immediately; poll /api/jobs/{id} or subscribe via WebSocket.
    """
    if song_type not in GENRE_PROFILES:
        raise HTTPException(400, f"Unknown song_type: {song_type}")

    api_key = os.environ.get("HIGGSFIELD_API_KEY", "")
    if not api_key:
        raise HTTPException(500, "HIGGSFIELD_API_KEY not configured on server")

    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    clips_dir = job_dir / "clips"
    job_dir.mkdir()
    clips_dir.mkdir()

    # Save uploads
    img_path = job_dir / f"artist{Path(image.filename or '.jpg').suffix}"
    aud_path = job_dir / f"song{Path(audio.filename or '.mp3').suffix}"
    with open(img_path, "wb") as f:
        f.write(await image.read())
    with open(aud_path, "wb") as f:
        f.write(await audio.read())

    JOBS[job_id] = {
        "status": "queued",
        "progress": 0,
        "total_clips": 0,
        "done_clips": 0,
        "output": None,
        "error": None,
        "song_type": song_type,
        "bpm": override_bpm,
    }

    background_tasks.add_task(
        _run_generation_job,
        job_id=job_id,
        job_dir=job_dir,
        clips_dir=clips_dir,
        img_path=img_path,
        aud_path=aud_path,
        song_type=song_type,
        override_bpm=override_bpm,
        api_key=api_key,
    )
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Poll job status."""
    if job_id not in JOBS:
        raise HTTPException(404, "Job not found")
    return JOBS[job_id]


@app.get("/api/jobs/{job_id}/download")
async def download_video(job_id: str):
    """Download the assembled music video."""
    if job_id not in JOBS:
        raise HTTPException(404, "Job not found")
    job = JOBS[job_id]
    if job["status"] != "done":
        raise HTTPException(409, f"Job not ready yet: {job['status']}")
    output = Path(job["output"])
    if not output.exists():
        raise HTTPException(404, "Output file missing")
    return FileResponse(
        str(output),
        media_type="video/mp4",
        filename="lipsync_video.mp4",
    )


# --------------------------------------------------------------------------- #
# WebSocket — real-time progress
# --------------------------------------------------------------------------- #

@app.websocket("/ws/{job_id}")
async def websocket_progress(websocket: WebSocket, job_id: str):
    await websocket.accept()
    if job_id not in WS_CONNECTIONS:
        WS_CONNECTIONS[job_id] = []
    WS_CONNECTIONS[job_id].append(websocket)
    try:
        # Immediately send current state
        if job_id in JOBS:
            await websocket.send_json(JOBS[job_id])
        while True:
            # Keep alive ping
            await asyncio.sleep(10)
            await websocket.send_json({"ping": True})
    except WebSocketDisconnect:
        pass
    finally:
        if job_id in WS_CONNECTIONS:
            WS_CONNECTIONS[job_id] = [
                w for w in WS_CONNECTIONS[job_id] if w is not websocket
            ]


# --------------------------------------------------------------------------- #
# Background job runner
# --------------------------------------------------------------------------- #

async def _run_generation_job(
    job_id: str,
    job_dir: Path,
    clips_dir: Path,
    img_path: Path,
    aud_path: Path,
    song_type: str,
    override_bpm: Optional[float],
    api_key: str,
) -> None:
    async def update(status: str, **kwargs):
        JOBS[job_id].update({"status": status, **kwargs})
        await _ws_broadcast(job_id, JOBS[job_id])

    try:
        # 1. Analyse audio
        await update("analyzing", message="Analyzing audio...")
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(aud_path, override_bpm=override_bpm)
        JOBS[job_id]["bpm"] = round(analysis.bpm, 1)

        # 2. Segment
        await update("segmenting", message="Segmenting into clips...")
        segmenter = AudioSegmenter()
        segments = segmenter.segment(analysis)

        # 3. Build prompts
        await update("prompting", message="Building lip-sync prompts...")
        engine = PromptEngine()
        prompts = engine.build_prompts(analysis, segments, song_type)

        total = len(prompts)
        JOBS[job_id]["total_clips"] = total
        await _ws_broadcast(job_id, JOBS[job_id])

        # 4. Generate clips
        await update("generating", message=f"Generating {total} clips with Nano Banana Pro 2...")

        progress_counter = {"done": 0}

        def _progress(done: int, total: int, msg: str) -> None:
            progress_counter["done"] = done
            JOBS[job_id]["done_clips"] = done
            JOBS[job_id]["progress"] = int((done / total) * 80)  # 0-80%

        async with HiggsfieldClient(api_key=api_key) as client:
            builder = SequenceBuilder(
                client=client,
                image_path=img_path,
                output_dir=clips_dir,
                max_concurrent=3,
            )
            clips = await builder.build(prompts, progress_cb=_progress)

        # 5. Assemble
        await update("assembling", message="Assembling final video...", progress=85)
        clip_paths = [c.video_path for c in clips]
        clip_durations = [p.duration_seconds for p in prompts]
        output_path = job_dir / "final_lipsync.mp4"

        assembler = VideoAssembler()
        assembler.assemble(
            clips=clip_paths,
            clip_durations=clip_durations,
            audio_path=aud_path,
            output_path=output_path,
        )

        await update(
            "done",
            message="Music video ready!",
            progress=100,
            output=str(output_path),
        )

    except Exception as e:
        logger.exception("Generation job %s failed", job_id)
        await update("failed", error=str(e), message=f"Error: {e}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    uvicorn.run(
        "web.main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        reload=True,
    )
