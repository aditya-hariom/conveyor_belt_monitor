"""Configuration schema and YAML/JSON serialization for Conveyor Belt Monitor."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple
import json
import yaml


@dataclass
class SourceConfig:
    """Video input and output settings."""

    source: str = "0"  # File path, webcam index ("0"), or RTSP URL
    target_width: Optional[int] = 1280
    target_height: Optional[int] = 720
    fps_override: Optional[float] = None
    loop_video: bool = False
    max_frames: Optional[int] = None
    output_video_path: Optional[str] = None
    output_metrics_csv: Optional[str] = None
    display: bool = True


@dataclass
class DetectorConfig:
    """YOLOv8n object detector settings (with optional belt-surface hybrid mode)."""

    backend: str = "yolo"  # "yolo", "belt_surface", or "hybrid"
    model_path: str = "yolov8n.pt"
    device: str = "auto"  # "auto", "cpu", "cuda", "cuda:0"
    conf_threshold: float = 0.35
    low_conf_threshold: float = 0.15  # Passed to ByteTrack second stage
    iou_threshold: float = 0.45
    imgsz: int = 416  # 416 or 640 for edge speed/accuracy tradeoff
    classes: Optional[List[int]] = None  # None = all classes; e.g. [39, 41, 47]
    custom_classes: Optional[List[str]] = None  # Optional YOLO-World text prompts
    agnostic_nms: bool = True  # Suppress duplicate class detections on same object
    max_det: int = 50
    half: bool = False  # FP16 on CUDA GPUs
    roi_normalized: Optional[Tuple[float, float, float, float]] = None  # x1, y1, x2, y2
    belt_filter_polygon_norm: Optional[List[Tuple[float, float]]] = None  # Keep objects on belt
    min_box_area_px: int = 400
    max_box_area_ratio: float = 0.55  # Reject giant false positives covering frame


@dataclass
class TrackerConfig:
    """ByteTrack-style multi-object tracker settings."""

    track_high_thresh: float = 0.35
    track_low_thresh: float = 0.15
    new_track_thresh: float = 0.40
    match_thresh: float = 0.70  # Max assignment cost (1 - IoU + dist penalty)
    second_match_thresh: float = 0.80
    unconfirmed_match_thresh: float = 0.80
    max_time_lost: int = 20  # Frames before a lost track is removed
    min_hits_to_confirm: int = 2
    distance_cost_weight: float = 0.25  # Helps disambiguate touching objects
    max_center_dist_ratio: float = 1.5  # Relative to object diagonal


@dataclass
class CounterConfig:
    """Virtual counting line configuration."""

    # Normalized [0..1] coordinates for line endpoints
    line_p1_norm: Tuple[float, float] = (0.52, 0.20)
    line_p2_norm: Tuple[float, float] = (0.52, 0.88)
    # Direction: "left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top", "any"
    direction: str = "left_to_right"
    hysteresis_px: float = 8.0  # Deadband around line to prevent jitter double-counts
    segment_margin_px: float = 25.0  # Allowed extension along line segment ends


@dataclass
class CalibrationConfig:
    """Camera spatial calibration (homography or scale-factor)."""

    mode: str = "scale"  # "none", "scale", "homography"
    # Scale mode: known physical distance between two normalized points
    scale_p1_norm: Tuple[float, float] = (0.20, 0.30)
    scale_p2_norm: Tuple[float, float] = (0.20, 0.75)
    scale_known_distance_m: float = 0.60
    # Homography mode: 4 normalized image points -> 4 world points in meters
    homography_image_points_norm: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (0.18, 0.34),
            (0.84, 0.34),
            (0.92, 0.80),
            (0.10, 0.80),
        ]
    )
    homography_world_points_m: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (0.0, 0.0),
            (1.60, 0.0),
            (1.60, 0.60),
            (0.0, 0.60),
        ]
    )


@dataclass
class SpeedConfig:
    """Individual object speed estimation settings."""

    ema_alpha: float = 0.30  # Temporal smoothing factor (0 < alpha <= 1)
    window_frames: int = 5  # Displacement lookback window for noise reduction
    min_dt_sec: float = 1e-3
    max_speed_mps: float = 8.0  # Outlier clamp when calibrated
    max_speed_pxps: float = 4000.0  # Outlier clamp when uncalibrated
    stationary_thresh_mps: float = 0.02
    stationary_thresh_pxps: float = 8.0


@dataclass
class BeltSpeedConfig:
    """Independent conveyor belt surface speed estimation settings."""

    # Belt surface ROI as normalized polygon [(x, y), ...] or rectangle [x1, y1, x2, y2]
    roi_polygon_norm: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (0.14, 0.35),
            (0.86, 0.35),
            (0.90, 0.78),
            (0.10, 0.78),
        ]
    )
    object_mask_padding_px: int = 16  # Margin around object boxes masked from flow
    max_corners: int = 160
    feature_quality: float = 0.01
    min_feature_distance: int = 12
    min_valid_features: int = 8  # Below this -> low-texture warning
    fb_error_thresh_px: float = 2.0  # Forward-backward optical flow consistency
    ema_alpha: float = 0.25
    # Dominant belt travel direction unit vector in image space (e.g. (1, 0) = +x)
    # Set to None to measure total 2D planar speed magnitude
    expected_direction: Optional[Tuple[float, float]] = (1.0, 0.0)
    stop_speed_thresh_mps: float = 0.03
    stop_speed_thresh_pxps: float = 10.0
    stop_debounce_frames: int = 5
    run_debounce_frames: int = 3
    use_dense_fallback: bool = True


@dataclass
class DisplayConfig:
    """Industrial HUD rendering settings."""

    show_trails: bool = True
    trail_length: int = 20
    show_belt_roi: bool = True
    show_belt_vectors: bool = True
    show_confidence: bool = True
    window_name: str = "Guardex AI - Conveyor Belt Monitor"


@dataclass
class AppConfig:
    """Top-level configuration container."""

    source: SourceConfig = field(default_factory=SourceConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    counter: CounterConfig = field(default_factory=CounterConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    belt_speed: BeltSpeedConfig = field(default_factory=BeltSpeedConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        def _build(dc_cls, section_name: str):
            raw = data.get(section_name, {}) or {}
            # Convert lists back to tuples where expected for norm points
            fixed = {}
            for k, v in raw.items():
                if k.endswith("_norm") and isinstance(v, list):
                    if v and isinstance(v[0], list):
                        fixed[k] = [tuple(pt) for pt in v]
                    else:
                        fixed[k] = tuple(v)
                elif k == "homography_world_points_m" and isinstance(v, list):
                    fixed[k] = [tuple(pt) for pt in v]
                elif k == "expected_direction" and isinstance(v, list):
                    fixed[k] = tuple(v)
                else:
                    fixed[k] = v
            return dc_cls(**fixed)

        return cls(
            source=_build(SourceConfig, "source"),
            detector=_build(DetectorConfig, "detector"),
            tracker=_build(TrackerConfig, "tracker"),
            counter=_build(CounterConfig, "counter"),
            calibration=_build(CalibrationConfig, "calibration"),
            speed=_build(SpeedConfig, "speed"),
            belt_speed=_build(BeltSpeedConfig, "belt_speed"),
            display=_build(DisplayConfig, "display"),
        )

    @classmethod
    def load_yaml(cls, path: str | Path) -> "AppConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)
