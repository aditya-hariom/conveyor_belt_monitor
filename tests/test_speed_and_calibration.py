"""Unit tests for SpatialCalibrator and ObjectSpeedEstimator."""

import sys
from pathlib import Path
import math

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration import SpatialCalibrator
from config import CalibrationConfig, SpeedConfig
from speed_estimator import ObjectSpeedEstimator
from tracker import TrackedObject


def test_uncalibrated_px_per_second():
    cal = SpatialCalibrator(CalibrationConfig(mode="none"))
    cal.update_frame_size(1000, 500)
    est = ObjectSpeedEstimator(SpeedConfig(ema_alpha=1.0, window_frames=4), cal)

    fps = 25.0
    px_per_sec = 250.0  # 10 px/frame
    for i in range(10):
        tr = TrackedObject(
            track_id=1,
            bbox=(0, 0, 20, 20),
            confidence=0.9,
            class_id=0,
            class_name="obj",
            center=(100.0 + i * (px_per_sec / fps), 250.0),
            velocity_px_per_frame=(10.0, 0.0),
            age=i + 1,
            hits=i + 1,
            time_since_update=0,
        )
        res = est.update([tr], i / fps)

    assert res[1].unit == "px/s"
    assert abs(res[1].speed - px_per_sec) < 1.0


def test_homography_perspective_speed_accuracy():
    # World belt plane: 2.0m x 0.8m trapezoid imaged with perspective foreshortening
    w, h = 1280, 720
    world_pts = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 0.8], [0.0, 0.8]], dtype=np.float32)
    img_pts = np.array(
        [[260.0, 240.0], [1020.0, 240.0], [1180.0, 580.0], [100.0, 580.0]],
        dtype=np.float32,
    )
    img_norm = [(float(x / w), float(y / h)) for x, y in img_pts]
    world_list = [(float(x), float(y)) for x, y in world_pts]

    cal_cfg = CalibrationConfig(
        mode="homography",
        homography_image_points_norm=img_norm,
        homography_world_points_m=world_list,
    )
    cal = SpatialCalibrator(cal_cfg)
    cal.update_frame_size(w, h)
    assert cal.is_calibrated

    # Inverse homography maps world meters -> image pixels
    H_inv, _ = cv2.findHomography(world_pts, img_pts)

    est = ObjectSpeedEstimator(SpeedConfig(ema_alpha=0.5, window_frames=4), cal)
    true_speed_mps = 0.60
    fps = 30.0
    for i in range(20):
        wx = 0.2 + (true_speed_mps / fps) * i
        wy = 0.35
        pt_px = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float32), H_inv)[0, 0]
        tr = TrackedObject(
            track_id=5,
            bbox=(pt_px[0] - 20, pt_px[1] - 20, pt_px[0] + 20, pt_px[1] + 20),
            confidence=0.9,
            class_id=39,
            class_name="bottle",
            center=(float(pt_px[0]), float(pt_px[1])),
            velocity_px_per_frame=(0.0, 0.0),
            age=i + 1,
            hits=i + 1,
            time_since_update=0,
        )
        out = est.update([tr], i / fps)

    assert out[5].unit == "m/s"
    assert math.isclose(out[5].speed, true_speed_mps, abs_tol=0.02)
