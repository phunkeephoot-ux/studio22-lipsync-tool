# 🎤 LipSync Tool
### Studio 22 Phunkee Phoot Productions — Pine Bluff, AR

> AI-powered music video lip-sync generator using **Nano Banana Pro 2** (Higgsfield AI).
> Upload an artist photo + song → get a fully lip-synced music video, BPM-aligned and genre-aware.

---

## Features

| Feature | Details |
|---|---|
| **10 genre profiles** | Trap, Boom Bap, Uptempo Club, Double Time, Motivational, Rage Rap, R&B ♂/♀, Blues ♂/♀ |
| **Auto BPM detection** | librosa beat tracker with confidence score |
| **Bar-aligned clips** | Segments snapped to musical downbeats |
| **Motion profiles** | Per-genre mouth speed, openness, head motion, intensity |
| **Nano Banana Pro 2** | Higgsfield image-to-video, 4s clips, 24 fps, 1080×1080 |
| **Auto-fallback** | Falls back to Nano Banana 2 if Pro 2 unavailable |
| **FFmpeg assembly** | Concat → audio mux → final MP4, placeholders for failed clips |
| **Web UI** | Drag-and-drop, real-time WebSocket progress, video preview |
| **CLI** | Full pipeline from terminal, dry-run prompt preview |

---

## Quick Start

### 1. Install

```bash
cd lipsync-tool
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macOS: brew install ffmpeg  |  Ubuntu: sudo apt install ffmpeg
```

### 2. Set API key

```bash
cp .env.example .env
# Edit .env and paste your HIGGSFIELD_API_KEY
export HIGGSFIELD_API_KEY=your_key_here
```

Get a key at **https://higgsfield.ai**

### 3. Run

**Web UI:**
```bash
uvicorn web.main:app --reload --port 8000
# Open http://localhost:8000
```

**CLI:**
```bash
# List all genres
python -m cli.main genres

# Analyze a song (get BPM, segment count, sample prompt)
python -m cli.main analyze my_song.mp3 --type trap_rap

# Generate lip-sync video (dry-run first — no API calls)
python -m cli.main generate artist.jpg my_song.mp3 --type trap_rap --dry-run

# Full generation
python -m cli.main generate artist.jpg my_song.mp3 \
  --type boom_bap_rap \
  --output music_video.mp4
```

---

## Supported Song Types

| ID | Label | Typical BPM | Intensity |
|---|---|---|---|
| `trap_rap` | Trap Rap | 70–130 | moderate |
| `boom_bap_rap` | Boom Bap Rap | 85–98 | high |
| `uptempo_club_rap` | Uptempo Club Rap | 120–145 | high |
| `double_time_rap` | Double Time Rap | 80–130 | high |
| `motivational_rap` | Motivational Rap | 78–105 | moderate |
| `rage_rap` | Rage Rap | 140–175 | extreme |
| `rnb_male` | R&B Singer (Male) | 60–100 | moderate |
| `rnb_female` | R&B Singer (Female) | 60–100 | moderate |
| `blues_male` | Blues Singer (Male) | 50–80 | subtle |
| `blues_female` | Blues Singer (Female) | 50–80 | subtle |

---

## How It Works

```
Artist Photo + Song
        │
        ▼
1. Audio Analysis (librosa)
   • BPM detection with confidence score
   • Beat times, downbeat times
   • Energy envelope + peak detection

        │
        ▼
2. Segmentation (4-second clips, snapped to downbeats)

        │
        ▼
3. Prompt Engine
   • Genre profile → mouth speed, openness, head motion
   • BPM calibrated speed descriptor
   • Energy-aware peak behavior
   • Nano Banana Pro 2 optimised prompt

        │
        ▼
4. Higgsfield Generation (concurrent, with retry)
   • POST /generate/video with image + prompt
   • Poll until completed, download clip
   • Up to 3 concurrent jobs

        │
        ▼
5. FFmpeg Assembly
   • Concat all clips
   • Mux original audio (320k AAC)
   • Output final .mp4
```

---

## Testing

```bash
pytest tests/ -v --cov=src
```

Tests are fully offline — no API keys needed for the test suite.
FFmpeg tests are skipped automatically if ffmpeg is not installed.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HIGGSFIELD_API_KEY` | *(required)* | Higgsfield AI API key |
| `WORK_DIR` | `/tmp/lipsync_jobs` | Job output directory |
| `PORT` | `8000` | Web server port |

---

## Project Structure

```
lipsync-tool/
├── src/
│   ├── audio/
│   │   ├── analyzer.py        # BPM, beats, energy analysis
│   │   └── segmenter.py       # Clip segmentation, downbeat snapping
│   ├── lipsync/
│   │   ├── genre_profiles.py  # All 10 genre motion profiles
│   │   ├── prompt_engine.py   # BPM + genre → Nano Banana Pro 2 prompts
│   │   └── sequence_builder.py # Async concurrent generation + retry
│   ├── api/
│   │   └── higgsfield_client.py # Higgsfield REST API client
│   └── video/
│       └── assembler.py       # FFmpeg concat + audio mux
├── web/
│   ├── main.py               # FastAPI server + WebSocket progress
│   └── static/               # Drag-drop UI (HTML/CSS/JS)
├── cli/
│   └── main.py               # CLI: analyze | generate | genres
├── tests/                    # Full test suite (offline)
└── .github/workflows/ci.yml  # GitHub Actions CI
```

---

*Built for Studio 22 Phunkee Phoot Productions · Pine Bluff, AR*
