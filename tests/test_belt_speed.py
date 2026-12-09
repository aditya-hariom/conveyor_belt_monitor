"""Unit tests for independent ConveyorBeltSpeedEstimator."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from belt_speed import ConveyorBeltSpeedEstimator
from calibration import SpatialCalibrator
from config import BeltSpeedConfig, CalibrationConfig


def _make_textured_belt(w: int = 640, h: int = 360, shift_x: int = 0) -> np.ndarray:
    """Create a deterministic high-texture belt surface image shifted horizontally by shift_x."""
    rng = np.random.default_rng(42)
    tile = rng.integers(60, 190, size=(h, w, 3), dtype=np.uint8)
    # Add crisp slats/chevrons so corner tracking is strong
    for x in range(0, w, 40):
        tile[80:280, x : x + 4] = (210, 210, 210)
    return np.roll(tile, shift_x, axis=1)


def test_belt_speed_independent_of_object_and_stop_restart():
    w, h = 640, 360
    cal = SpatialCalibrator(
        CalibrationConfig(
            mode="scale",
            scale_p1_norm=(0.1, 0.5),
            scale_p2_norm=(0.9, 0.5),
            scale_known_distance_m=1.024,  # 512 px -> 0.002 m/px
        )
    )
    cal.update_frame_size(w, h)

    belt_cfg = BeltSpeedConfig(
        roi_polygon_norm=[(0.1, 0.25), (0.9, 0.25), (0.9, 0.75), (0.1, 0.75)],
        ema_alpha=0.5,
        stop_debounce_frames=4,
        run_debounce_frames=2,
    )
    est = ConveyorBeltSpeedEstimator(belt_cfg, cal)

    fps = 25.0
    belt_shift_per_frame = 6  # 6 px/frame * 25 fps * 0.002 m/px = 0.30 m/s
    total_shift = 0
    states = []

    for i in range(45):
        if 15 <= i < 30:
            # Belt STOPPED
            step = 0
        else:
            step = belt_shift_per_frame
        total_shift += step
        frame = _make_textured_belt(w, h, total_shift)

        # Draw a distracting fast-moving object moving in the OPPOSITE direction!
        obj_x1 = max(20, 520 - i * 12)
        obj_x2 = min(w - 20, obj_x1 + 90)
        obj_box = (float(obj_x1), 130.0, float(obj_x2), 230.0)
        frame[130:230, obj_x1:obj_x2] = (30, 60, 230)

        st = est.update(frame, i / fps, [obj_box])
        states.append(st)

    # Phase 1: Running around 0.30 m/s despite object moving backwards
    assert states[12].status == "RUNNING"
    assert abs(states[12].speed - 0.30) < 0.05, f"Got {states[12].speed}"
    assert states[12].texture_ok

    # Phase 2: Stopped
    assert states[27].status == "STOPPED"
    assert states[27].speed < 0.03

    # Phase 3: Restarted
    assert states[42].status == "RUNNING"
    assert abs(states[42].speed - 0.30) < 0.05


def test_low_texture_belt_flagged():
    w, h = 640, 360
    cal = SpatialCalibrator(CalibrationConfig(mode="none"))
    cal.update_frame_size(w, h)
    est = ConveyorBeltSpeedEstimator(BeltSpeedConfig(min_valid_features=8), cal)

    blank = np.full((h, w, 3), 180, dtype=np.uint8)
    est.update(blank, 0.0, [])
    st = est.update(blank, 0.04, [])
    assert not st.texture_ok
    assert st.valid_features < 8
