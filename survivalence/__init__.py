"""
Survivalence - AI Video Intelligence System
============================================
Production-ready behavior prediction from surveillance streams.

Modules:
    ingestion   - Video source management (RTSP, webcam, file)
    detection   - Object detection (YOLOv8)
    tracking    - Multi-object tracking (ByteTrack/DeepSORT)
    pose        - Pose estimation and motion descriptors
    behavior    - Temporal behavior modeling (LSTM/GRU/Transformer)
    risk_engine - Alert generation and rule engine
    api         - FastAPI REST + WebSocket server
    dashboard   - Web-based monitoring dashboard
    storage     - Database and file persistence
    analytics   - Statistics, heatmaps, and metrics
    mlops       - Model versioning, review pipelines
    evaluation  - Precision/recall/delay benchmarking
"""

__version__ = "1.0.0"
__author__ = "Survivalence Team"
