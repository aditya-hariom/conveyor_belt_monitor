"""Unit tests for LineCounter: directional crossing, jitter hysteresis, and anti-duplication."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CounterConfig
from counter import LineCounter
from tracker import TrackedObject


def _track(tid: int, cx: float, cy: float) -> TrackedObject:
    return TrackedObject(
        track_id=tid,
        bbox=(cx - 20, cy - 20, cx + 20, cy + 20),
        confidence=0.9,
        class_id=39,
        class_name="bottle",
        center=(cx, cy),
        velocity_px_per_frame=(8.0, 0.0),
        age=5,
        hits=5,
        time_since_update=0,
    )


def test_correct_counting_and_duplicate_prevention():
    cfg = CounterConfig(
        line_p1_norm=(0.5, 0.2),
        line_p2_norm=(0.5, 0.8),
        direction="left_to_right",
        hysteresis_px=8.0,
    )
    counter = LineCounter(cfg)
    w, h = 1000, 500  # Line at x = 500, y in [100, 400]

    # Object moves left-to-right across x=500, then jitters back and forth near x=500
    xs = [450, 480, 495, 502, 515, 498, 512, 485, 520, 560]
    for idx, x in enumerate(xs):
        counter.update([_track(1, x, 250)], w, h, idx)

    assert counter.total_count == 1
    assert 1 in counter.counted_ids


def test_wrong_direction_not_counted():
    cfg = CounterConfig(
        line_p1_norm=(0.5, 0.2),
        line_p2_norm=(0.5, 0.8),
        direction="left_to_right",
        hysteresis_px=6.0,
    )
    counter = LineCounter(cfg)
    w, h = 1000, 500

    for idx, x in enumerate([560, 520, 480, 440]):
        counter.update([_track(7, x, 250)], w, h, idx)

    assert counter.total_count == 0


def test_outside_segment_not_counted():
    cfg = CounterConfig(
        line_p1_norm=(0.5, 0.3),
        line_p2_norm=(0.5, 0.7),
        direction="left_to_right",
        segment_margin_px=10.0,
    )
    counter = LineCounter(cfg)
    w, h = 1000, 500  # y in [150, 350]

    for idx, x in enumerate([460, 490, 515, 545]):
        counter.update([_track(3, x, 50)], w, h, idx)  # y=50 well above belt line

    assert counter.total_count == 0
