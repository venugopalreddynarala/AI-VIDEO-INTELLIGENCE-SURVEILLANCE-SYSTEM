# Survivalence

**Production-ready AI video intelligence system that predicts suspicious and dangerous human behavior from surveillance streams.**

Survivalence goes far beyond basic object detection — it reasons across time, tracks individuals, models motion patterns, and generates risk-based alerts with full explanations.

---

## Architecture Overview

```
┌─────────────┐    ┌───────────┐    ┌──────────┐    ┌──────────────┐
│  Ingestion   │───▶│ Detection │───▶│ Tracking │───▶│    Pose      │
│ RTSP/File/   │    │  YOLOv8   │    │ ByteTrack│    │  Estimation  │
│  Webcam      │    │  (batch)  │    │ + Kalman │    │ YOLOv8-Pose  │
└─────────────┘    └───────────┘    └──────────┘    └──────┬───────┘
                                                           │
        ┌──────────────────────────────────────────────────┘
        ▼
┌──────────────────┐    ┌─────────────┐    ┌──────────────────┐
│ Behavior Analysis│───▶│ Risk Engine │───▶│   Storage/API    │
│ Rules + Neural   │    │ Severity +  │    │ PostgreSQL/Redis │
│ Transformer/LSTM │    │ Dedup + Esc │    │ FastAPI + WS     │
└──────────────────┘    └─────────────┘    └──────────────────┘
                                                    │
                                           ┌────────┴────────┐
                                           │   Dashboard     │
                                           │  Live Feeds +   │
                                           │  Alerts + Charts│
                                           └─────────────────┘
```

## Detected Behaviors

| Behavior | Method | Description |
|----------|--------|-------------|
| **Abandoned Object** | Rule + Neural | Stationary object with owner departed beyond threshold distance |
| **Loitering** | Rule + Neural | Person remaining in a small spatial area beyond dwell time limit |
| **Sudden Running** | Rule + Neural | Velocity/acceleration spike sustained over multiple frames |
| **Aggression** | Rule + Neural | Close proximity + high pose energy between individuals |
| **Restricted Zone Violation** | Rule + Neural | Person entering a defined polygon zone beyond grace period |

Each alert includes: event type, probability score, track IDs, camera ID, timestamp, severity level, and human-readable explanation.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Object Detection | YOLOv8m (ultralytics) |
| Pose Estimation | YOLOv8m-Pose |
| Tracking | Custom ByteTrack with Kalman filtering |
| Temporal Modeling | Transformer / LSTM / GRU (PyTorch) |
| API | FastAPI + WebSocket |
| Database | PostgreSQL + SQLAlchemy 2.0 (async) |
| Cache | Redis (aioredis) |
| Frontend | Vanilla JS + Chart.js dashboard |
| Deployment | Docker Compose |

## Project Structure

```
survivalence/
├── config/
│   └── default.yaml            # Full system configuration
├── survivalence/
│   ├── core/
│   │   ├── config.py           # Pydantic config loader
│   │   ├── logging.py          # structlog setup
│   │   ├── models.py           # Data types & API schemas
│   │   └── perf.py             # Performance monitoring
│   ├── ingestion/
│   │   ├── source.py           # RTSP/File/Webcam sources
│   │   └── manager.py          # Multi-source async manager
│   ├── detection/
│   │   └── detector.py         # YOLOv8 object detector
│   ├── tracking/
│   │   └── tracker.py          # ByteTrack multi-object tracker
│   ├── pose/
│   │   └── estimator.py        # Pose estimation + motion features
│   ├── behavior/
│   │   ├── temporal_model.py   # Transformer/LSTM/GRU models
│   │   ├── detectors.py        # 5 rule-based behavior detectors
│   │   └── analyzer.py         # Hybrid rule + neural analyzer
│   ├── risk_engine/
│   │   └── engine.py           # Alert lifecycle & severity
│   ├── storage/
│   │   ├── schemas.py          # SQLAlchemy ORM models
│   │   ├── database.py         # Async database manager
│   │   └── cache.py            # Redis cache layer
│   ├── analytics/
│   │   └── engine.py           # Heatmaps, dwell times, stats
│   ├── api/
│   │   ├── app.py              # FastAPI application factory
│   │   ├── pipeline.py         # Pipeline orchestrator
│   │   └── routers/
│   │       ├── alerts.py       # Alert CRUD endpoints
│   │       ├── cameras.py      # Camera management
│   │       ├── analytics.py    # Analytics & export
│   │       ├── system.py       # System status & config
│   │       ├── websocket.py    # Real-time WS streams
│   │       ├── review.py       # Human review queue
│   │       └── dashboard.py    # Dashboard page serving
│   ├── dashboard/
│   │   ├── templates/          # HTML templates
│   │   └── static/             # CSS & JS assets
│   ├── mlops/
│   │   └── pipeline.py         # Model registry, clip saver, export
│   └── evaluation/
│       └── metrics.py          # Precision, recall, F1, delays
├── main.py                     # CLI entry point
├── Dockerfile                  # Multi-stage production image
├── docker-compose.yml          # Full stack orchestration
├── requirements.txt            # Python dependencies
└── .env.example                # Environment template
```

## Quick Start

### Prerequisites

- Python 3.11+
- PostgreSQL 14+
- Redis 7+
- NVIDIA GPU (recommended) with CUDA 11.8+ for real-time processing

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone <repo-url> survivalence
cd survivalence

# Configure environment
cp .env.example .env
# Edit .env with your settings

# Start all services
docker compose up -d

# View logs
docker compose logs -f app
```

The dashboard will be available at `http://localhost:8000`.

### Option 2: Local Development

```bash
# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Start PostgreSQL and Redis (ensure they're running)
# Configure connection strings in config/default.yaml or via env vars

# Run the server
python main.py serve --reload --port 8000
```

### Option 3: Minimal Demo (No GPU)

The system degrades gracefully without GPU. Detection will run on CPU (slower but functional):

```bash
pip install -r requirements.txt
python main.py serve --port 8000
```

## Configuration

All settings are in `config/default.yaml`. Key sections:

```yaml
system:
  device: auto              # auto | cpu | cuda | cuda:0
  max_workers: 4

ingestion:
  sources:
    - id: cam_01
      type: rtsp
      url: rtsp://camera-ip:554/stream

detection:
  model: yolov8m.pt
  confidence_threshold: 0.5

behavior:
  events:
    loitering:
      max_spatial_extent: 50.0
      min_dwell_time: 30.0

risk_engine:
  severity_thresholds:
    critical: 0.9
    high: 0.75
    medium: 0.5
```

Environment variables override config: `SURVIVALENCE__SECTION__KEY=value`.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/alerts` | List alerts with filters |
| GET | `/api/alerts/active` | Active alerts only |
| POST | `/api/alerts/{id}/acknowledge` | Acknowledge an alert |
| POST | `/api/alerts/{id}/resolve` | Resolve an alert |
| POST | `/api/alerts/{id}/false-alarm` | Mark as false alarm |
| GET | `/api/cameras` | List cameras with stats |
| GET | `/api/analytics/stats` | Global analytics |
| GET | `/api/analytics/heatmap/{camera_id}` | Activity heatmap |
| GET | `/api/analytics/timeline` | Event timeline |
| GET | `/api/system/status` | System health |
| WS | `/ws/alerts` | Real-time alert stream |
| WS | `/ws/stream/{camera_id}` | Live video stream |

Full interactive docs at `http://localhost:8000/docs`.

## Evaluation

Run evaluation against ground truth annotations:

```bash
python main.py evaluate \
    --gt ground_truth.json \
    --pred predictions.json \
    --output report.json
```

Ground truth format:
```json
[
  {
    "event_id": "gt_001",
    "event_type": "loitering",
    "camera_id": "cam_01",
    "start_time": 1700000000.0,
    "end_time": 1700000060.0,
    "track_ids": [5]
  }
]
```

Metrics computed: Precision, Recall, F1 (global + per-type), False Positive Rate, Detection Delay (mean/median/P90), ID Switch Rate, Confidence Calibration.

## MLOps

### Low-Confidence Clip Saving

Clips with confidence below the threshold are automatically saved for human review and retraining. Configure in `config/default.yaml`:

```yaml
mlops:
  save_low_confidence: true
  confidence_save_threshold: 0.6
  max_saved_clips: 10000
```

### Model Registry

```python
from survivalence.mlops.pipeline import ModelRegistry

registry = ModelRegistry("data/models")
registry.register("behavior_v2", "2.0.1", "transformer", "checkpoints/best.pt",
                   metrics={"f1": 0.87, "precision": 0.91})
registry.promote("2.0.1")
```

### Retraining Export

```bash
python main.py export --clip-dir data/retraining_clips --output data/training_export
```

## Dashboard

The web dashboard provides:

- **Live Camera Grid** – Real-time MJPEG streams with track overlays
- **Alert Panel** – Severity-coded alerts with acknowledge/resolve actions
- **Incident Search** – Filter by camera, type, severity, time range
- **Metrics** – Total alerts, active count, critical events, camera count, pipeline FPS
- **Timeline Chart** – Hourly event distribution over 24 hours
- **Event Distribution** – Doughnut chart of event types
- **Activity Heatmaps** – Per-camera spatial heatmaps

## Design Decisions

1. **Hybrid Analysis**: Rule-based detectors provide interpretable, tunable baselines. Neural temporal models capture complex motion patterns. Weighted fusion combines both for robust predictions.

2. **ByteTrack from Scratch**: Custom implementation allows full control over association thresholds, trajectory history, and velocity tracking needed for behavior analysis.

3. **Frozen Dataclasses for Hot Path**: Core pipeline uses `@dataclass(frozen=True)` for thread safety on the hot path; Pydantic models are used at API boundaries.

4. **Per-Camera Async Tasks**: Each camera runs in its own async task with a `ThreadPoolExecutor` for CPU/GPU-bound stages (detection, pose), avoiding blocking the event loop.

5. **Alert Lifecycle**: Full state machine (active → acknowledged → resolved / false_alarm) with cooldown, escalation, deduplication, and evidence capture.

## Future Extensions

- **Re-identification**: Cross-camera person re-ID using appearance embeddings
- **Scene Understanding**: Context-aware behavior analysis (indoor/outdoor, crowd density)
- **Federated Learning**: Privacy-preserving model updates across distributed deployments
- **ONNX/TensorRT**: Optimized inference for edge deployment
- **Prometheus/Grafana**: Production monitoring and alerting integration
- **Alembic Migrations**: Schema versioning for database upgrades

## License

Proprietary. All rights reserved.
