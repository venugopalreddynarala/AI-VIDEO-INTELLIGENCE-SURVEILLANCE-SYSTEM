"""
Object Detector using YOLOv8.

Design Decision:
    We use Ultralytics YOLOv8 as the primary detector because it provides
    state-of-the-art accuracy with excellent inference speed and built-in
    support for FP16, batching, and multiple export formats (ONNX, TensorRT).

    The detector is class-filtered: we only keep detections for classes
    relevant to surveillance (person, bag, knife, etc.) to reduce noise.

    GPU auto-detection with CPU fallback ensures the system works on any
    hardware with graceful degradation.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from survivalence.core.config import DetectionConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import BoundingBox, Detection, FramePacket
from survivalence.core.perf import Timer

logger = get_logger(__name__)

# COCO class names we care about (id -> name)
SURVEILLANCE_CLASSES: Dict[int, str] = {
    0: "person",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    43: "knife",
}


class ObjectDetector:
    """YOLOv8-based object detector with surveillance-focused filtering.

    Attributes:
        config: Detection configuration parameters.
        model: Loaded YOLOv8 model instance.
        device: Torch device (cuda/cpu).
        target_class_ids: Set of COCO class IDs to keep.
    """

    def __init__(self, config: DetectionConfig, device: str = "auto") -> None:
        self.config = config
        self.device = self._resolve_device(device)
        self.model = None
        self.target_class_ids: set = set()
        self._warmup_done = False

    def _resolve_device(self, device: str) -> str:
        """Determine actual device, falling back to CPU if GPU unavailable."""
        if torch is None:
            return "cpu"
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda:0"
            logger.warning("GPU not available, falling back to CPU")
            return "cpu"
        if "cuda" in device and not torch.cuda.is_available():
            logger.warning("Requested GPU not available, falling back to CPU")
            return "cpu"
        return device

    def load(self) -> None:
        """Load YOLOv8 model and prepare for inference."""
        try:
            from ultralytics import YOLO

            logger.info("Loading detection model",
                        model=self.config.model, device=self.device)

            self.model = YOLO(self.config.model)

            # Build target class ID set from config
            name_to_id = {v: k for k, v in SURVEILLANCE_CLASSES.items()}
            for cls_name in self.config.target_classes:
                if cls_name in name_to_id:
                    self.target_class_ids.add(name_to_id[cls_name])

            # Warmup with dummy input
            self._warmup()

            logger.info("Detection model loaded",
                        classes=len(self.target_class_ids),
                        device=self.device)

        except Exception as e:
            logger.error("Failed to load detection model", error=str(e))
            raise

    def _warmup(self) -> None:
        """Run a dummy inference to warm up the model and CUDA kernels."""
        if self.model is None:
            return
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model.predict(
            dummy,
            device=self.device,
            verbose=False,
            conf=self.config.confidence_threshold,
        )
        self._warmup_done = True
        logger.debug("Detector warmed up")

    def detect(self, packet: FramePacket) -> FramePacket:
        """Run detection on a frame packet, populating packet.detections.

        Args:
            packet: FramePacket with frame data.

        Returns:
            Same packet with detections populated.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        with Timer("detection") as t:
            results = self.model.predict(
                packet.frame,
                device=self.device,
                conf=self.config.confidence_threshold,
                iou=self.config.nms_threshold,
                imgsz=self.config.input_size,
                half=self.config.half_precision and "cuda" in self.device,
                verbose=False,
                agnostic_nms=self.config.agnostic_nms,
            )

        detections: List[Detection] = []

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)

                for i in range(len(xyxy)):
                    cls_id = int(cls_ids[i])

                    # Filter to surveillance-relevant classes
                    if self.target_class_ids and cls_id not in self.target_class_ids:
                        continue

                    cls_name = SURVEILLANCE_CLASSES.get(cls_id, f"class_{cls_id}")

                    bbox = BoundingBox(
                        x1=float(xyxy[i][0]),
                        y1=float(xyxy[i][1]),
                        x2=float(xyxy[i][2]),
                        y2=float(xyxy[i][3]),
                        confidence=float(confs[i]),
                        class_name=cls_name,
                        class_id=cls_id,
                    )

                    detection = Detection(
                        bbox=bbox,
                        frame_idx=packet.frame_idx,
                        timestamp=packet.timestamp,
                        camera_id=packet.camera_id,
                    )
                    detections.append(detection)

        packet.detections = detections
        packet.processing_times["detection"] = t.elapsed_ms

        return packet

    def detect_batch(self, packets: List[FramePacket]) -> List[FramePacket]:
        """Run detection on a batch of frames for better GPU utilization.

        Args:
            packets: List of FramePackets.

        Returns:
            Same packets with detections populated.
        """
        if not packets:
            return packets

        frames = [p.frame for p in packets]

        with Timer("detection_batch") as t:
            results = self.model.predict(
                frames,
                device=self.device,
                conf=self.config.confidence_threshold,
                iou=self.config.nms_threshold,
                imgsz=self.config.input_size,
                half=self.config.half_precision and "cuda" in self.device,
                verbose=False,
            )

        for idx, (packet, result) in enumerate(zip(packets, results)):
            detections = []
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)

                for i in range(len(xyxy)):
                    cls_id = int(cls_ids[i])
                    if self.target_class_ids and cls_id not in self.target_class_ids:
                        continue

                    cls_name = SURVEILLANCE_CLASSES.get(cls_id, f"class_{cls_id}")
                    bbox = BoundingBox(
                        x1=float(xyxy[i][0]),
                        y1=float(xyxy[i][1]),
                        x2=float(xyxy[i][2]),
                        y2=float(xyxy[i][3]),
                        confidence=float(confs[i]),
                        class_name=cls_name,
                        class_id=cls_id,
                    )
                    detections.append(Detection(
                        bbox=bbox,
                        frame_idx=packet.frame_idx,
                        timestamp=packet.timestamp,
                        camera_id=packet.camera_id,
                    ))

            packet.detections = detections
            packet.processing_times["detection"] = t.elapsed_ms / len(packets)

        return packets

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def get_info(self) -> Dict:
        """Return detector metadata."""
        return {
            "model": self.config.model,
            "device": self.device,
            "confidence_threshold": self.config.confidence_threshold,
            "target_classes": list(self.config.target_classes),
            "input_size": self.config.input_size,
            "half_precision": self.config.half_precision,
            "loaded": self.is_loaded,
            "warmed_up": self._warmup_done,
        }
