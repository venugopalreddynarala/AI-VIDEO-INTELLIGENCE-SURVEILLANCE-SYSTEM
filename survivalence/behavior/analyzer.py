"""
Behavior Analyzer - orchestrates all behavior detection.

Design Decision:
    The analyzer combines rule-based detectors (which provide interpretable,
    tunable alerts) with the neural temporal model (which captures subtle
    patterns from data). The final probability for each event is a weighted
    combination of both signals. This hybrid approach provides:

    1. Working out-of-the-box without training data (rules alone)
    2. Improved accuracy when a trained temporal model is available
    3. Explainable alerts with clear trigger logic
    4. Tunable thresholds per deployment scenario
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from survivalence.core.config import BehaviorConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import BehaviorEvent, EventType, FramePacket
from survivalence.core.perf import Timer
from survivalence.behavior.detectors import (
    AbandonedObjectDetector,
    AggressionDetector,
    BaseDetector,
    LoiteringDetector,
    RestrictedZoneDetector,
    SuddenRunningDetector,
)
from survivalence.behavior.temporal_model import TemporalBehaviorModel

logger = get_logger(__name__)


class BehaviorAnalyzer:
    """Central behavior analysis engine.

    Runs all rule-based detectors and optionally integrates neural model
    predictions for enhanced accuracy.
    """

    def __init__(self, config: BehaviorConfig, device: str = "cpu") -> None:
        self.config = config
        self.device = device

        # Initialize rule-based detectors
        self.detectors: List[BaseDetector] = [
            AbandonedObjectDetector(config),
            LoiteringDetector(config),
            SuddenRunningDetector(config),
            AggressionDetector(config),
            RestrictedZoneDetector(config),
        ]

        # Initialize temporal model (optional enhancement)
        self.temporal_model: Optional[TemporalBehaviorModel] = None
        self._neural_weight = 0.3  # Weight of neural vs rule-based score
        self._event_buffer: List[BehaviorEvent] = []

    def load_temporal_model(self) -> bool:
        """Build and load the temporal behavior model."""
        try:
            self.temporal_model = TemporalBehaviorModel(self.config, self.device)
            self.temporal_model.build()
            loaded = self.temporal_model.load_weights()
            if loaded:
                logger.info("Temporal model loaded and active")
            else:
                logger.info("Temporal model built with random weights (no pre-trained)")
            return True
        except Exception as e:
            logger.warning("Temporal model unavailable", error=str(e))
            self.temporal_model = None
            return False

    def analyze(self, packet: FramePacket) -> FramePacket:
        """Run all behavior analysis on a frame packet.

        Steps:
        1. Run each rule-based detector
        2. If temporal model is loaded, run neural predictions on person tracks
        3. Combine scores for final event probabilities
        4. Attach events to packet

        Args:
            packet: FramePacket with tracks and (optionally) pose features.

        Returns:
            Same packet with events populated.
        """
        with Timer("behavior") as t:
            all_events: List[BehaviorEvent] = []

            # Run rule-based detectors
            for detector in self.detectors:
                try:
                    events = detector.process(packet)
                    all_events.extend(events)
                except Exception as e:
                    logger.error("Detector error",
                                 detector=type(detector).__name__, error=str(e))

            # Run neural model enhancement if available
            if self.temporal_model is not None:
                neural_events = self._run_neural_analysis(packet)
                all_events = self._merge_events(all_events, neural_events)

        packet.events = all_events
        packet.processing_times["behavior"] = t.elapsed_ms

        if all_events:
            logger.info("Behavior events detected",
                        camera_id=packet.camera_id,
                        count=len(all_events),
                        types=[e.event_type.value for e in all_events])

        return packet

    def _run_neural_analysis(self, packet: FramePacket) -> List[BehaviorEvent]:
        """Run temporal model on tracks with available features."""
        events = []

        for track in packet.tracks:
            if track.class_name != "person" or track.features is None:
                continue

            if track.features.ndim < 2 or track.features.shape[0] < 5:
                continue

            try:
                probs = self.temporal_model.predict(track.features)
                # probs shape: (num_classes,) mapping to EVENT_CLASSES

                for idx, (event_name, prob) in enumerate(
                    zip(TemporalBehaviorModel.EVENT_CLASSES, probs)
                ):
                    if prob > 0.3:
                        event_type = EventType(event_name)
                        event = BehaviorEvent(
                            event_type=event_type,
                            probability=float(prob),
                            involved_track_ids=[track.track_id],
                            camera_id=packet.camera_id,
                            start_timestamp=packet.timestamp,
                            end_timestamp=packet.timestamp,
                            bounding_boxes=[track.bbox],
                            frame_idx=packet.frame_idx,
                            explanation=f"Neural model: {event_name} P={prob:.2f}",
                        )
                        events.append(event)
            except Exception as e:
                logger.debug("Neural prediction failed", track_id=track.track_id,
                             error=str(e))

        return events

    def _merge_events(
        self,
        rule_events: List[BehaviorEvent],
        neural_events: List[BehaviorEvent],
    ) -> List[BehaviorEvent]:
        """Merge rule-based and neural events, combining probabilities.

        For events detected by both systems, use weighted combination.
        For events detected by only one, apply a discount factor.
        """
        # Index neural events by (event_type, track_ids)
        neural_index: Dict[str, BehaviorEvent] = {}
        for e in neural_events:
            key = f"{e.event_type.value}_{sorted(e.involved_track_ids)}"
            neural_index[key] = e

        merged = []
        matched_neural_keys = set()

        for rule_event in rule_events:
            key = f"{rule_event.event_type.value}_{sorted(rule_event.involved_track_ids)}"
            neural_event = neural_index.get(key)

            if neural_event:
                # Both systems agree - combine scores
                combined_prob = (
                    (1.0 - self._neural_weight) * rule_event.probability
                    + self._neural_weight * neural_event.probability
                )
                rule_event.probability = min(combined_prob * 1.1, 1.0)  # Boost
                rule_event.explanation += f" | Neural confirms: P={neural_event.probability:.2f}"
                matched_neural_keys.add(key)

            merged.append(rule_event)

        # Add unmatched neural events with discounted confidence
        for key, ne in neural_index.items():
            if key not in matched_neural_keys and ne.probability > 0.5:
                ne.probability *= 0.7  # Discount neural-only
                ne.explanation += " (neural-only, no rule match)"
                merged.append(ne)

        return merged

    def get_detector(self, event_type: EventType) -> Optional[BaseDetector]:
        """Get a specific detector by event type."""
        for d in self.detectors:
            if d.event_type == event_type:
                return d
        return None

    def get_restricted_zone_detector(self) -> RestrictedZoneDetector:
        """Get the restricted zone detector for zone management."""
        for d in self.detectors:
            if isinstance(d, RestrictedZoneDetector):
                return d
        raise RuntimeError("RestrictedZoneDetector not found")

    def reset(self) -> None:
        """Reset all detector states."""
        for d in self.detectors:
            d.reset()
