"""
Survivalence – MLOps Module
Model versioning, low-confidence clip saving, retraining data export,
and model lifecycle management.
"""

from __future__ import annotations

import json
import shutil
import hashlib
import asyncio
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


# ── Data Structures ────────────────────────────────────────────

@dataclass
class ModelVersion:
    """Tracks a specific model version."""
    model_id: str
    version: str
    architecture: str          # transformer | lstm | gru
    checkpoint_path: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metrics: dict = field(default_factory=dict)       # precision, recall, f1, etc.
    config_snapshot: dict = field(default_factory=dict)
    is_active: bool = False
    sha256: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RetrainingClip:
    """A low-confidence or flagged clip saved for retraining."""
    clip_id: str
    camera_id: str
    event_type: str
    confidence: float
    reason: str               # low_confidence | false_alarm | human_flagged
    video_path: str
    metadata_path: str
    frame_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    label: Optional[str] = None   # human-assigned ground truth


# ── Model Registry ─────────────────────────────────────────────

class ModelRegistry:
    """
    Manages model versions and promotes/rollbacks.
    Stores metadata in a JSON manifest alongside checkpoints.
    """

    def __init__(self, registry_dir: str = "data/models"):
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_dir / "manifest.json"
        self.versions: dict[str, ModelVersion] = {}
        self._load_manifest()

    def _load_manifest(self):
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text())
                for v in data.get("versions", []):
                    mv = ModelVersion(**v)
                    self.versions[mv.version] = mv
                logger.info("model_registry_loaded", count=len(self.versions))
            except Exception as e:
                logger.error("manifest_load_error", error=str(e))

    def _save_manifest(self):
        data = {"versions": [v.to_dict() for v in self.versions.values()]}
        self.manifest_path.write_text(json.dumps(data, indent=2))

    def _compute_hash(self, path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def register(
        self,
        model_id: str,
        version: str,
        architecture: str,
        checkpoint_path: str,
        metrics: dict | None = None,
        config_snapshot: dict | None = None,
    ) -> ModelVersion:
        """Register a new model version."""
        src = Path(checkpoint_path)
        if not src.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Copy checkpoint into registry
        dest_dir = self.registry_dir / model_id / version
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.name
        shutil.copy2(src, dest)

        mv = ModelVersion(
            model_id=model_id,
            version=version,
            architecture=architecture,
            checkpoint_path=str(dest),
            metrics=metrics or {},
            config_snapshot=config_snapshot or {},
            sha256=self._compute_hash(dest),
        )
        self.versions[version] = mv
        self._save_manifest()
        logger.info("model_registered", model_id=model_id, version=version)
        return mv

    def promote(self, version: str) -> ModelVersion:
        """Set a version as the active production model."""
        if version not in self.versions:
            raise KeyError(f"Version not found: {version}")

        for v in self.versions.values():
            v.is_active = False
        self.versions[version].is_active = True
        self._save_manifest()
        logger.info("model_promoted", version=version)
        return self.versions[version]

    def get_active(self) -> ModelVersion | None:
        """Return the currently active model version."""
        for v in self.versions.values():
            if v.is_active:
                return v
        return None

    def rollback(self) -> ModelVersion | None:
        """Rollback to the previous version."""
        sorted_versions = sorted(
            self.versions.values(),
            key=lambda v: v.created_at,
            reverse=True,
        )
        active = self.get_active()
        for v in sorted_versions:
            if v != active:
                return self.promote(v.version)
        return None

    def list_versions(self, model_id: str | None = None) -> list[ModelVersion]:
        versions = list(self.versions.values())
        if model_id:
            versions = [v for v in versions if v.model_id == model_id]
        return sorted(versions, key=lambda v: v.created_at, reverse=True)


# ── Clip Saver ─────────────────────────────────────────────────

class ClipSaver:
    """
    Saves low-confidence or flagged video clips for human review
    and eventual model retraining.
    """

    def __init__(
        self,
        output_dir: str = "data/retraining_clips",
        confidence_threshold: float = 0.6,
        max_clips: int = 10000,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = confidence_threshold
        self.max_clips = max_clips
        self.clip_count = len(list(self.output_dir.glob("*.json")))

    def should_save(self, confidence: float, reason: str = "low_confidence") -> bool:
        """Determine if a clip should be saved."""
        if self.clip_count >= self.max_clips:
            return False
        if reason in ("false_alarm", "human_flagged"):
            return True
        return confidence < self.threshold

    async def save_clip(
        self,
        clip_id: str,
        camera_id: str,
        event_type: str,
        confidence: float,
        frames: list,                 # list of numpy arrays
        reason: str = "low_confidence",
        metadata: dict | None = None,
    ) -> RetrainingClip | None:
        """Save a clip with metadata for retraining."""
        if not self.should_save(confidence, reason):
            return None

        clip_dir = self.output_dir / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        # Save frames as individual images
        video_path = clip_dir / "frames"
        video_path.mkdir(exist_ok=True)

        loop = asyncio.get_event_loop()
        frame_count = 0
        try:
            import cv2
            for i, frame in enumerate(frames):
                fp = video_path / f"frame_{i:04d}.jpg"
                await loop.run_in_executor(
                    None, lambda f=frame, p=str(fp): cv2.imwrite(p, f)
                )
                frame_count += 1
        except ImportError:
            logger.warning("cv2_not_available", msg="Saving frame data as numpy")
            import numpy as np
            for i, frame in enumerate(frames):
                fp = video_path / f"frame_{i:04d}.npy"
                np.save(str(fp), frame)
                frame_count += 1

        # Save metadata
        meta_path = clip_dir / "metadata.json"
        clip = RetrainingClip(
            clip_id=clip_id,
            camera_id=camera_id,
            event_type=event_type,
            confidence=confidence,
            reason=reason,
            video_path=str(video_path),
            metadata_path=str(meta_path),
            frame_count=frame_count,
        )

        meta = {
            "clip": asdict(clip),
            "extra": metadata or {},
        }
        meta_path.write_text(json.dumps(meta, indent=2))

        self.clip_count += 1
        logger.info(
            "clip_saved",
            clip_id=clip_id,
            event_type=event_type,
            confidence=confidence,
            reason=reason,
            frames=frame_count,
        )
        return clip

    def list_clips(
        self,
        event_type: str | None = None,
        labeled_only: bool = False,
    ) -> list[RetrainingClip]:
        """List saved retraining clips."""
        clips = []
        for meta_file in self.output_dir.rglob("metadata.json"):
            try:
                data = json.loads(meta_file.read_text())
                clip = RetrainingClip(**data["clip"])
                if event_type and clip.event_type != event_type:
                    continue
                if labeled_only and clip.label is None:
                    continue
                clips.append(clip)
            except Exception:
                continue
        return sorted(clips, key=lambda c: c.created_at, reverse=True)

    def label_clip(self, clip_id: str, label: str) -> bool:
        """Apply a human label to a clip."""
        meta_path = self.output_dir / clip_id / "metadata.json"
        if not meta_path.exists():
            return False
        data = json.loads(meta_path.read_text())
        data["clip"]["label"] = label
        meta_path.write_text(json.dumps(data, indent=2))
        logger.info("clip_labeled", clip_id=clip_id, label=label)
        return True


# ── Retraining Data Exporter ───────────────────────────────────

class RetrainingExporter:
    """
    Exports labeled clips into a format suitable for model retraining:
    - Sequences of feature vectors (motion descriptors)
    - Labels mapping
    - Train/val split
    """

    def __init__(self, clip_saver: ClipSaver, output_dir: str = "data/training_export"):
        self.clip_saver = clip_saver
        self.output_dir = Path(output_dir)

    def export(
        self,
        event_types: list[str] | None = None,
        val_ratio: float = 0.2,
    ) -> dict:
        """
        Export labeled clips to training format.
        Returns summary statistics.
        """
        import random

        self.output_dir.mkdir(parents=True, exist_ok=True)

        clips = self.clip_saver.list_clips(labeled_only=True)
        if event_types:
            clips = [c for c in clips if c.event_type in event_types]

        if not clips:
            logger.warning("no_labeled_clips")
            return {"total": 0, "train": 0, "val": 0}

        random.shuffle(clips)
        split_idx = int(len(clips) * (1 - val_ratio))
        train_clips = clips[:split_idx]
        val_clips = clips[split_idx:]

        # Create split directories
        for split_name, split_clips in [("train", train_clips), ("val", val_clips)]:
            split_dir = self.output_dir / split_name
            split_dir.mkdir(exist_ok=True)

            manifest = []
            for clip in split_clips:
                # Copy clip directory
                src = Path(clip.video_path).parent
                dst = split_dir / clip.clip_id
                if src.exists() and not dst.exists():
                    shutil.copytree(src, dst)

                manifest.append({
                    "clip_id": clip.clip_id,
                    "event_type": clip.event_type,
                    "label": clip.label,
                    "confidence": clip.confidence,
                    "frame_count": clip.frame_count,
                })

            # Write manifest
            manifest_path = split_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2))

        # Label mapping
        all_labels = sorted(set(c.label for c in clips if c.label))
        label_map = {label: idx for idx, label in enumerate(all_labels)}
        (self.output_dir / "label_map.json").write_text(json.dumps(label_map, indent=2))

        summary = {
            "total": len(clips),
            "train": len(train_clips),
            "val": len(val_clips),
            "labels": label_map,
        }
        (self.output_dir / "export_summary.json").write_text(json.dumps(summary, indent=2))

        logger.info("retraining_export_complete", **summary)
        return summary
