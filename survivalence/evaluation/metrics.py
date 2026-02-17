"""
Survivalence – Evaluation Module
Comprehensive metrics computation for behavior prediction:
  - Precision / Recall / F1 per event type
  - False positive rate and false alarm rate
  - Detection delay (time from ground truth onset to first alert)
  - ID switch rate (tracking continuity)
  - Confusion matrix
  - Confidence calibration
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


# ── Data Structures ────────────────────────────────────────────

@dataclass
class GroundTruthEvent:
    """A ground truth annotation."""
    event_id: str
    event_type: str
    camera_id: str
    start_time: float       # epoch seconds
    end_time: float
    track_ids: list[int] = field(default_factory=list)
    zone: str = ""


@dataclass
class PredictedEvent:
    """A system-generated prediction/alert."""
    event_id: str
    event_type: str
    camera_id: str
    timestamp: float         # epoch seconds of first detection
    probability: float
    track_ids: list[int] = field(default_factory=list)
    severity: str = ""


@dataclass
class MatchResult:
    """Matching between GT and predicted events."""
    gt_event: GroundTruthEvent
    pred_event: Optional[PredictedEvent]
    matched: bool
    detection_delay: float = 0.0   # seconds from GT start to prediction
    iou_temporal: float = 0.0


@dataclass
class EvaluationReport:
    """Complete evaluation summary."""
    total_gt: int = 0
    total_pred: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    false_positive_rate: float = 0.0

    # Per event type
    per_type: dict = field(default_factory=dict)

    # Detection delay
    mean_detection_delay: float = 0.0
    median_detection_delay: float = 0.0
    p90_detection_delay: float = 0.0

    # Tracking
    id_switches: int = 0
    id_switch_rate: float = 0.0

    # Confusion matrix: { gt_type: { pred_type: count } }
    confusion_matrix: dict = field(default_factory=dict)

    # Calibration: list of (predicted_prob, actual_positive)
    calibration_bins: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ── Evaluator ──────────────────────────────────────────────────

class BehaviorEvaluator:
    """
    Evaluates behavior prediction performance against ground truth.

    Matching:
    - A predicted event matches a GT event if they share the same camera,
      event type, and the prediction timestamp falls within
      [gt_start - tolerance, gt_end + tolerance].
    - Each GT event matches at most one prediction (earliest).
    - Unmatched predictions are false positives.
    - Unmatched GT events are false negatives.
    """

    EVENT_TYPES = [
        "abandoned_object",
        "loitering",
        "sudden_running",
        "aggression",
        "restricted_zone",
    ]

    def __init__(self, tolerance_seconds: float = 10.0):
        self.tolerance = tolerance_seconds

    def evaluate(
        self,
        ground_truth: list[GroundTruthEvent],
        predictions: list[PredictedEvent],
    ) -> EvaluationReport:
        """Run full evaluation."""
        report = EvaluationReport(
            total_gt=len(ground_truth),
            total_pred=len(predictions),
        )

        # Match events
        matches, fp_preds = self._match_events(ground_truth, predictions)

        # Global counts
        tp = sum(1 for m in matches if m.matched)
        fn = sum(1 for m in matches if not m.matched)
        fp = len(fp_preds)

        report.true_positives = tp
        report.false_positives = fp
        report.false_negatives = fn
        report.precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        report.recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        report.f1 = (
            2 * report.precision * report.recall / (report.precision + report.recall)
            if (report.precision + report.recall) > 0 else 0.0
        )
        report.false_positive_rate = fp / report.total_pred if report.total_pred > 0 else 0.0

        # Detection delays
        delays = [m.detection_delay for m in matches if m.matched and m.detection_delay >= 0]
        if delays:
            report.mean_detection_delay = float(np.mean(delays))
            report.median_detection_delay = float(np.median(delays))
            report.p90_detection_delay = float(np.percentile(delays, 90))

        # Per-type metrics
        report.per_type = self._per_type_metrics(ground_truth, predictions, matches, fp_preds)

        # Confusion matrix
        report.confusion_matrix = self._confusion_matrix(matches, fp_preds)

        # Calibration
        report.calibration_bins = self._calibration(predictions, ground_truth)

        logger.info(
            "evaluation_complete",
            tp=tp, fp=fp, fn=fn,
            precision=f"{report.precision:.3f}",
            recall=f"{report.recall:.3f}",
            f1=f"{report.f1:.3f}",
        )
        return report

    def _match_events(
        self,
        gt_events: list[GroundTruthEvent],
        predictions: list[PredictedEvent],
    ) -> tuple[list[MatchResult], list[PredictedEvent]]:
        """Match predictions to GT events greedily by earliest prediction."""
        # Sort predictions by timestamp
        preds_sorted = sorted(predictions, key=lambda p: p.timestamp)
        matched_gt: set[str] = set()
        matched_pred: set[str] = set()
        results: list[MatchResult] = []

        for gt in gt_events:
            best_match = None
            best_delay = float("inf")

            for pred in preds_sorted:
                if pred.event_id in matched_pred:
                    continue
                if pred.camera_id != gt.camera_id:
                    continue
                if pred.event_type != gt.event_type:
                    continue

                # Check temporal overlap with tolerance
                if pred.timestamp < gt.start_time - self.tolerance:
                    continue
                if pred.timestamp > gt.end_time + self.tolerance:
                    continue

                delay = pred.timestamp - gt.start_time
                if delay < best_delay:
                    best_delay = delay
                    best_match = pred

            if best_match:
                matched_gt.add(gt.event_id)
                matched_pred.add(best_match.event_id)
                results.append(MatchResult(
                    gt_event=gt,
                    pred_event=best_match,
                    matched=True,
                    detection_delay=best_delay,
                ))
            else:
                results.append(MatchResult(
                    gt_event=gt,
                    pred_event=None,
                    matched=False,
                ))

        # Unmatched predictions → false positives
        fp_preds = [p for p in predictions if p.event_id not in matched_pred]

        return results, fp_preds

    def _per_type_metrics(
        self,
        gt_events: list[GroundTruthEvent],
        predictions: list[PredictedEvent],
        matches: list[MatchResult],
        fp_preds: list[PredictedEvent],
    ) -> dict:
        """Compute precision/recall/F1 per event type."""
        per_type = {}

        for etype in self.EVENT_TYPES:
            tp = sum(1 for m in matches if m.matched and m.gt_event.event_type == etype)
            fn = sum(1 for m in matches if not m.matched and m.gt_event.event_type == etype)
            fp = sum(1 for p in fp_preds if p.event_type == etype)

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            delays = [
                m.detection_delay for m in matches
                if m.matched and m.gt_event.event_type == etype
            ]

            per_type[etype] = {
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "mean_delay": round(float(np.mean(delays)), 2) if delays else None,
                "support": tp + fn,
            }

        return per_type

    def _confusion_matrix(
        self,
        matches: list[MatchResult],
        fp_preds: list[PredictedEvent],
    ) -> dict:
        """Build a confusion matrix of GT type → predicted type."""
        matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for m in matches:
            gt_type = m.gt_event.event_type
            if m.matched and m.pred_event:
                pred_type = m.pred_event.event_type
            else:
                pred_type = "missed"
            matrix[gt_type][pred_type] += 1

        # False positives (no matching GT)
        for p in fp_preds:
            matrix["none"][p.event_type] += 1

        return {k: dict(v) for k, v in matrix.items()}

    def _calibration(
        self,
        predictions: list[PredictedEvent],
        gt_events: list[GroundTruthEvent],
        n_bins: int = 10,
    ) -> list[dict]:
        """
        Compute calibration curve: for each confidence bin,
        what fraction are true positives?
        """
        if not predictions:
            return []

        # Build quick lookup: (camera, type, time_window) → GT exists
        gt_lookup = set()
        for gt in gt_events:
            gt_lookup.add((gt.camera_id, gt.event_type))

        bins = [{"bin_start": i / n_bins, "bin_end": (i + 1) / n_bins,
                 "count": 0, "positive": 0, "avg_confidence": 0.0, "accuracy": 0.0}
                for i in range(n_bins)]

        for pred in predictions:
            bin_idx = min(int(pred.probability * n_bins), n_bins - 1)
            bins[bin_idx]["count"] += 1
            bins[bin_idx]["avg_confidence"] += pred.probability

            # Simple check: does a GT event exist for this camera+type?
            if (pred.camera_id, pred.event_type) in gt_lookup:
                bins[bin_idx]["positive"] += 1

        for b in bins:
            if b["count"] > 0:
                b["avg_confidence"] = round(b["avg_confidence"] / b["count"], 4)
                b["accuracy"] = round(b["positive"] / b["count"], 4)

        return bins

    # ── ID Switch Tracking ─────────────────────────────────────

    def compute_id_switches(
        self,
        track_history: list[dict],
    ) -> tuple[int, float]:
        """
        Count ID switches from tracking output.
        
        track_history: list of dicts with keys:
            - frame_id: int
            - track_id: int
            - position: (x, y)
            
        An ID switch occurs when the same physical object (judged by
        spatial proximity between consecutive frames) is assigned
        different track IDs.
        
        Returns (switch_count, switch_rate)
        """
        if len(track_history) < 2:
            return 0, 0.0

        # Group by frame
        frames: dict[int, list] = defaultdict(list)
        for entry in track_history:
            frames[entry["frame_id"]].append(entry)

        frame_ids = sorted(frames.keys())
        switches = 0
        total_associations = 0

        for i in range(1, len(frame_ids)):
            prev_tracks = {t["track_id"]: t["position"] for t in frames[frame_ids[i - 1]]}
            curr_tracks = {t["track_id"]: t["position"] for t in frames[frame_ids[i]]}

            for curr_id, curr_pos in curr_tracks.items():
                total_associations += 1
                # Find closest track in previous frame
                min_dist = float("inf")
                closest_prev_id = None
                for prev_id, prev_pos in prev_tracks.items():
                    dist = np.sqrt(
                        (curr_pos[0] - prev_pos[0]) ** 2 +
                        (curr_pos[1] - prev_pos[1]) ** 2
                    )
                    if dist < min_dist:
                        min_dist = dist
                        closest_prev_id = prev_id

                # If the closest previous track has a different ID → switch
                if closest_prev_id is not None and closest_prev_id != curr_id and min_dist < 100:
                    switches += 1

        rate = switches / total_associations if total_associations > 0 else 0.0
        return switches, round(rate, 4)

    # ── Report I/O ─────────────────────────────────────────────

    def save_report(self, report: EvaluationReport, path: str):
        """Save evaluation report to JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report.to_dict(), indent=2, default=str))
        logger.info("evaluation_report_saved", path=path)

    def load_report(self, path: str) -> EvaluationReport:
        """Load evaluation report from JSON."""
        data = json.loads(Path(path).read_text())
        return EvaluationReport(**data)

    def print_report(self, report: EvaluationReport):
        """Print a formatted evaluation summary."""
        print("\n" + "=" * 60)
        print("  SURVIVALENCE EVALUATION REPORT")
        print("=" * 60)
        print(f"  Ground Truth Events: {report.total_gt}")
        print(f"  Predicted Events:    {report.total_pred}")
        print(f"  True Positives:      {report.true_positives}")
        print(f"  False Positives:     {report.false_positives}")
        print(f"  False Negatives:     {report.false_negatives}")
        print("-" * 60)
        print(f"  Precision:           {report.precision:.4f}")
        print(f"  Recall:              {report.recall:.4f}")
        print(f"  F1 Score:            {report.f1:.4f}")
        print(f"  FP Rate:             {report.false_positive_rate:.4f}")
        print("-" * 60)
        print(f"  Mean Detection Delay:   {report.mean_detection_delay:.2f}s")
        print(f"  Median Detection Delay: {report.median_detection_delay:.2f}s")
        print(f"  P90 Detection Delay:    {report.p90_detection_delay:.2f}s")

        if report.per_type:
            print("-" * 60)
            print("  Per-Type Metrics:")
            for etype, metrics in report.per_type.items():
                print(f"    {etype:<22} P={metrics['precision']:.3f}  "
                      f"R={metrics['recall']:.3f}  F1={metrics['f1']:.3f}  "
                      f"(n={metrics['support']})")

        print("=" * 60 + "\n")
