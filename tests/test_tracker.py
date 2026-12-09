"""Unit tests for ByteTracker: single/multi-object, touching objects, and missed detections."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import TrackerConfig
from detector import Detection
from tracker import ByteTracker


def _det(x1: float, y1: float, x2: float, y2: float, conf: float = 0.85, cls_id: int = 39) -> Detection:
    return Detection(bbox=(x1, y1, x2, y2), confidence=conf, class_id=cls_id, class_name="bottle")


def test_single_object_id_persistence():
    tracker = ByteTracker(TrackerConfig(min_hits_to_confirm=2))
    ids = []
    for i in range(12):
        x = 50.0 + i * 12.0
        tracks = tracker.update([_det(x, 200, x + 60, 280)])
        if tracks:
            ids.append(tracks[0].track_id)
    assert len(ids) == 11
    assert len(set(ids)) == 1


def test_touching_objects_no_id_switch():
    tracker = ByteTracker(TrackerConfig(min_hits_to_confirm=2))
    # Two objects moving side-by-side and touching (adjacent / slight overlap)
    id_pairs = []
    for i in range(15):
        x_lead = 140.0 + i * 10.0
        x_trail = 78.0 + i * 10.0  # 2 px overlap with x_lead when width=64
        dets = [
            _det(x_lead, 220, x_lead + 64, 300, conf=0.88),
            _det(x_trail, 220, x_trail + 64, 300, conf=0.86),
        ]
        tracks = tracker.update(dets)
        if len(tracks) == 2:
            # Sort by center x so we verify the leading vs trailing IDs never swap
            tracks_sorted = sorted(tracks, key=lambda t: t.center[0])
            id_pairs.append((tracks_sorted[0].track_id, tracks_sorted[1].track_id))

    assert len(id_pairs) >= 12
    assert len(set(id_pairs)) == 1, f"Expected stable IDs without swaps, got {id_pairs}"


def test_temporary_detection_failure_recovery():
    tracker = ByteTracker(TrackerConfig(min_hits_to_confirm=2, max_time_lost=15))
    seen_ids = set()
    for i in range(15):
        x = 60.0 + i * 10.0
        if i in (6, 7):
            # Complete missed detection for 2 frames
            dets = []
        elif i == 8:
            # Low-confidence blurred detection recovered by ByteTrack stage 2
            dets = [_det(x, 200, x + 60, 280, conf=0.22)]
        else:
            dets = [_det(x, 200, x + 60, 280, conf=0.85)]
        tracks = tracker.update(dets)
        for t in tracks:
            seen_ids.add(t.track_id)

    assert len(seen_ids) == 1, f"Expected single persistent ID across 2-frame dropout, got {seen_ids}"
