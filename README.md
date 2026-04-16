# Passive Face Recognition Attendance System

A production-ready, **local-first** passive attendance system powered by InsightFace and ByteTrack. Faces are detected and recognised automatically from a CCTV or webcam feed — no user interaction required.

---

## ✨ Features

| Category | Capability |
|---|---|
| **Detection** | InsightFace `buffalo_l` — GPU-accelerated (RTX 3060) |
| **Tracking** | ByteTrack / Kalman-IoU fallback — CPU, stable track IDs |
| **Recognition** | 512-d L2-normalised embeddings, multi-embedding per user, top-K matching |
| **Attendance** | Per-camera cooldown window, duplicate prevention, DB-warmed on restart |
| **Webhook** | Async, retries with exponential back-off, circuit breaker, idempotency key |
| **Storage** | MongoDB 7 (motor async driver) |
| **API** | FastAPI — members, attendance, unknown-face review, pipeline status |
| **Video** | Dual-thread grab/decode, frame skipping, auto-reconnect with back-off |
| **Deployment** | Docker Compose + NVIDIA CUDA 12.4 |

---

## 🗂️ Project Structure

```
face-recognition/
├── docker-compose.yml          # MongoDB + face-service
└── face-service/
    ├── Dockerfile
    ├── requirements.txt
    ├── .env.example            # Copy to .env and fill in values
    ├── models/                 # InsightFace weights (auto-downloaded, git-ignored)
    ├── static/unknown/         # Cropped unknown face images (git-ignored)
    ├── logs/                   # Rotating log files (git-ignored)
    └── app/
        ├── config.py           # All settings via pydantic-settings + .env
        ├── main.py             # FastAPI app, lifespan, all REST endpoints
        ├── pipeline.py         # Async processing loop (detect → track → recognise)
        ├── video_capture.py    # Dual-thread grab/decode with auto-reconnect
        ├── detection.py        # InsightFace wrapper, GPU warmup, quality gate
        ├── tracking.py         # ByteTrack + KalmanIoU fallback
        ├── recognition.py      # EmbeddingIndex, multi-embedding, confidence bands
        ├── attendance.py       # CooldownCache, AttendanceEvent, WebhookDispatcher
        └── database.py         # Motor async MongoDB client, full CRUD
```

---

## 🔧 Prerequisites

| Requirement | Version |
|---|---|
| NVIDIA GPU | RTX 3060 (or any CUDA-capable GPU) |
| NVIDIA Driver | ≥ 525 |
| CUDA | 12.x |
| Docker Engine | ≥ 24 |
| Docker Compose | ≥ 2.20 |
| NVIDIA Container Toolkit | latest |

> **Windows (WSL2)**: Install [NVIDIA CUDA on WSL2](https://docs.nvidia.com/cuda/wsl-user-guide/) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-org/face-recognition-attendance.git
cd face-recognition-attendance
```

### 2. Configure environment

```bash
cp face-service/.env.example face-service/.env
```

Edit `face-service/.env` and set at minimum:

```dotenv
# Webcam index OR RTSP URL
CAMERA_SOURCE=0
# CAMERA_SOURCE=rtsp://admin:password@192.168.1.100:554/stream1

# Logical camera name stored in attendance logs
CAMERA_ID=CAM-01
```

### 3. Create placeholder directories

```bash
mkdir -p face-service/models face-service/static/unknown face-service/logs
```

### 4. Build and run

```bash
docker compose up -d --build
docker compose logs -f face-service
```

> **First run**: InsightFace downloads `buffalo_l` (~700 MB) into `face-service/models/`. Subsequent starts are instant.

### 5. Verify

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "version": "1.0.0",
  "pipeline_running": true,
  "database": { "connected": true },
  "recognition": { "embeddings": 0, "members": 0 },
  "camera": { "is_running": true, "actual_fps": 14.8 }
}
```

---

## 🐞 Development (without Docker)

```bash
cd face-service

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Start MongoDB separately (Docker)
docker run -d -p 27017:27017 --name mongo mongo:7.0

# Copy and edit env
cp .env.example .env
# Set MONGO_URI=mongodb://localhost:27017

# Run
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 📡 API Reference

Interactive docs are available at **`http://localhost:8000/docs`** (Swagger UI).

### System

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | DB, camera, recognition index status |
| `GET` | `/pipeline/status` | Live pipeline results + FPS |
| `GET` | `/camera/stats` | Detailed frame grab/decode counters |

### Recognition

| Method | Path | Description |
|---|---|---|
| `POST` | `/recognize` | On-demand: base64 frame → detected faces + matches |
| `GET` | `/recognition/stats` | Embedding index size, load time, thresholds |
| `POST` | `/recognition/reload` | Force full reload from MongoDB |

### Members

| Method | Path | Description |
|---|---|---|
| `POST` | `/members` | Create member (no embedding yet) |
| `GET` | `/members` | Paginated list with name search |
| `GET` | `/members/{id}` | Single member |
| `PATCH` | `/members/{id}` | Update name / metadata |
| `DELETE` | `/members/{id}` | Delete member + all embeddings |
| `GET` | `/members/{id}/embeddings` | List embedding metadata |
| `DELETE` | `/members/{id}/embeddings/{emb_id}` | Delete single embedding |

### Attendance

| Method | Path | Description |
|---|---|---|
| `POST` | `/attendance` | Manual log (admin use) |
| `GET` | `/attendance` | Query logs — `member_id`, `camera_id`, `since`, `until`, `skip`, `limit` |
| `GET` | `/attendance/cooldown` | Full cooldown cache snapshot |
| `GET` | `/attendance/cooldown/{member_id}` | Per-member cooldown status |
| `DELETE` | `/attendance/cooldown/{member_id}` | Admin override — clear immediately |
| `GET` | `/attendance/webhook/stats` | Webhook delivery stats + circuit state |

### Unknown Faces

| Method | Path | Description |
|---|---|---|
| `GET` | `/unknown-faces` | Paginated unreviewed faces |
| `POST` | `/register-unknown` | Promote unknown → registered member |
| `POST` | `/unknown-faces/purge` | Delete oldest beyond storage limit |

---

## ⚙️ Configuration Reference

All settings are in `face-service/.env`. Every value has a default and can be overridden at runtime.

### Camera

| Variable | Default | Description |
|---|---|---|
| `CAMERA_SOURCE` | `0` | Webcam index or `rtsp://...` URL |
| `CAMERA_ID` | `CAM-01` | Logical name stored in attendance logs |
| `FRAME_WIDTH` | `640` | Resize width (maintains aspect ratio) |
| `PROCESS_EVERY_N_FRAMES` | `5` | Frame skip ratio (1 = process every frame) |
| `MAX_CAPTURE_FPS` | `0` | Max decode rate (0 = uncapped) |

### Detection

| Variable | Default | Description |
|---|---|---|
| `INSIGHTFACE_MODEL_NAME` | `buffalo_l` | Model bundle |
| `INSIGHTFACE_CTX_ID` | `0` | GPU device (0 = first GPU, -1 = CPU) |
| `DET_SCORE_THRESH` | `0.5` | Minimum detection confidence |
| `MIN_FACE_SIZE_PX` | `40` | Discard faces smaller than this |

### Recognition

| Variable | Default | Description |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.60` | Min similarity for UNCERTAIN match |
| `RECOGNITION_HIGH_THRESHOLD` | `0.70` | Min similarity for CERTAIN match |
| `MAX_EMBEDDINGS_PER_MEMBER` | `5` | Cap on stored face embeddings |

### Tracking

| Variable | Default | Description |
|---|---|---|
| `BYTETRACK_TRACK_THRESH` | `0.5` | High-confidence detection threshold |
| `BYTETRACK_MATCH_THRESH` | `0.8` | Min IoU for a valid track match |
| `BYTETRACK_BUFFER` | `30` | Frames to maintain lost tracks |
| `BYTETRACK_MIN_HITS` | `3` | Detections to confirm a new track |

### Attendance Cooldown

| Variable | Default | Description |
|---|---|---|
| `ATTENDANCE_COOLDOWN_SECONDS` | `600` | 10-minute default window |
| `ATTENDANCE_COOLDOWN_PER_CAMERA` | `true` | `true` = separate cooldown per camera |

### External Webhook

| Variable | Default | Description |
|---|---|---|
| `EXTERNAL_API_ENABLED` | `false` | Enable webhook delivery |
| `EXTERNAL_API_URL` | — | POST endpoint URL |
| `EXTERNAL_API_SECRET` | — | Sent as `Authorization: Bearer <secret>` |
| `WEBHOOK_MAX_RETRIES` | `3` | Attempts per event |
| `WEBHOOK_RETRY_DELAY_SECONDS` | `1.0` | Base delay (doubles each retry) |
| `WEBHOOK_CIRCUIT_OPEN_THRESHOLD` | `5` | Failures before circuit opens |
| `WEBHOOK_CIRCUIT_RESET_SECONDS` | `120` | Auto-reset delay |

---

## 🏗️ Architecture

```
Camera (RTSP / Webcam)
        │
        ▼
┌───────────────────────┐
│   VideoCapture        │  ← Dual-thread: Grab (drains buffer) + Decode (skips frames)
│   (video_capture.py)  │    Auto-reconnect with exponential back-off
└──────────┬────────────┘
           │ frame (every N grabs)
           ▼
┌───────────────────────┐
│   Pipeline Loop       │  ← AsyncIO task, offloads GPU to ThreadPoolExecutor
│   (pipeline.py)       │
└──────┬────────┬───────┘
       │        │
       ▼        ▼
┌──────────┐ ┌──────────────────────┐
│detection │ │  FaceTracker         │  ← ByteTrack (primary)
│(GPU)     │ │  KalmanIoU (fallback)│    TENTATIVE→CONFIRMED→LOST state machine
└──────┬───┘ └──────────┬───────────┘
       │ DetectedFace    │ TrackResult (track_id, is_new)
       └────────┬────────┘
                │ get_best_embedding_for_track (IoU match)
                ▼
┌───────────────────────────┐
│   EmbeddingIndex          │  ← In-memory NumPy matrix (N × 512)
│   (recognition.py)        │    Per-member max aggregation
│   CERTAIN / UNCERTAIN /   │    Lock-free reads, atomic tuple swap on write
│   UNKNOWN confidence      │
└──────────────┬────────────┘
               │ known member_id
               ▼
┌───────────────────────────┐
│   CooldownCache           │  ← Lock-free O(1) lookup
│   (attendance.py)         │    Key: (member_id, camera_id)
│                           │    Warmed from MongoDB on startup
└──────┬────────────────────┘
       │ if not on cooldown
       ▼
┌───────────────────────────┐    ┌──────────────────────────────┐
│   MongoDB                 │    │   WebhookDispatcher           │
│   attendance_logs         │    │   (attendance.py)             │
│   (database.py)           │    │   Shared httpx client         │
│                           │    │   Retry + circuit breaker     │
└───────────────────────────┘    └──────────────────────────────┘
```

---

## 📋 Data Flow: Registering an Unknown Face

```
Admin reviews GET /unknown-faces
       │
       │ unknown_id + member_id + name
       ▼
POST /register-unknown
   1. Fetch unknown face doc (embedding included)
   2. Check embedding cap (max 5 per member)
   3. upsert_member() → create or update member record
   4. insert_embedding() → store in MongoDB
   5. EmbeddingIndex.add_embedding() → live index update
   6. mark_unknown_processed(registered_as=member_id)
```

---

## 🗄️ MongoDB Collections

| Collection | Key Fields |
|---|---|
| `members` | `member_id` (unique), `name`, `metadata`, `created_at` |
| `embeddings` | `member_id`, `embedding` (512-d float32), `source`, `created_at` |
| `attendance_logs` | `member_id`, `timestamp`, `camera_id`, `similarity`, `track_id` |
| `unknown_faces` | `image_path`, `embedding`, `camera_id`, `detected_at`, `processed`, `registered_as` |

---

## 🔗 Webhook Payload

When `EXTERNAL_API_ENABLED=true`, a `POST` is sent to `EXTERNAL_API_URL` for each logged attendance event:

```json
{
  "event_id": "a3f2c1d4-...",
  "member_id": "EMP-001",
  "camera_id": "CAM-01",
  "timestamp": "2026-04-16T02:30:00+00:00",
  "similarity": 0.8742,
  "track_id": 17
}
```

Headers sent:
```
Content-Type:    application/json
Authorization:   Bearer <EXTERNAL_API_SECRET>   (if set)
Idempotency-Key: <event_id>
X-Camera-ID:     CAM-01
```

---

## 🔄 Upgrade Roadmap

| Milestone | Description |
|---|---|
| **Redis cooldown** | Replace `CooldownCache` with Redis `SETEX` for multi-instance support |
| **PostgreSQL + pgvector** | Replace MongoDB for >2 000 members with ANN vector search |
| **WebSocket overlay** | Stream live bounding boxes + IDs to a frontend |
| **Admin UI** | React/Vue dashboard for unknown-face review and member management |
| **Multi-camera** | `CameraManager` is already implemented — wire multiple sources |
| **HMAC signatures** | Add `X-Signature: HMAC-SHA256(secret, body)` to webhook for verification |

---

## 🤝 Contributing

1. Fork and create a feature branch: `git checkout -b feat/your-feature`
2. Keep commits focused — one logical change per commit
3. Run `ruff check app/` and `mypy app/` before pushing
4. Open a pull request with a clear description

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.
