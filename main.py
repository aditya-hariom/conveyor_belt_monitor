"""Real-Time Conveyor Belt Counter, Object Speed & Belt Speed Monitor (Guardex AI)."""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from belt_speed import BeltSpeedState, ConveyorBeltSpeedEstimator
from calibration import SpatialCalibrator
from config import AppConfig
from counter import CrossingEvent, LineCounter
from detector import Detection, ObjectDetector
from speed_estimator import ObjectSpeedEstimator, ObjectSpeedInfo
from tracker import ByteTracker, TrackedObject


@dataclass
class FrameResult:
    """Structured per-frame output from ConveyorMonitorPipeline."""

    frame_index: int
    timestamp_sec: float
    processing_fps: float
    inference_ms: float
    detections: List[Detection]
    tracks: List[TrackedObject]
    object_speeds: Dict[int, ObjectSpeedInfo]
    belt_state: BeltSpeedState
    new_crossings: List[CrossingEvent]
    total_count: int
    annotated_frame: np.ndarray


def _track_color(track_id: int) -> Tuple[int, int, int]:
    """Deterministic high-contrast BGR palette color per track ID."""
    palette = [
        (60, 220, 120),
        (255, 190, 40),
        (80, 165, 255),
        (220, 120, 255),
        (255, 120, 120),
        (100, 240, 230),
        (160, 255, 100),
    ]
    return palette[(track_id - 1) % len(palette)]


class ConveyorMonitorPipeline:
    """Modular end-to-end processing pipeline for conveyor CCTV feeds."""

    def __init__(self, config: AppConfig, detector: Optional[ObjectDetector] = None) -> None:
        self.config = config
        self.calibrator = SpatialCalibrator(config.calibration)
        self.detector = detector if detector is not None else ObjectDetector(config.detector)
        self.tracker = ByteTracker(config.tracker)
        self.counter = LineCounter(config.counter)
        self.speed_estimator = ObjectSpeedEstimator(config.speed, self.calibrator)
        self.belt_estimator = ConveyorBeltSpeedEstimator(config.belt_speed, self.calibrator)
        self._fps_window: Deque[float] = deque(maxlen=20)
        self._frame_index = 0

    def reset(self) -> None:
        self.tracker.reset()
        self.counter.reset()
        self.speed_estimator.reset()
        self.belt_estimator.reset()
        self._fps_window.clear()
        self._frame_index = 0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        render: bool = True,
    ) -> FrameResult:
        """Process a single BGR video frame and return analytics + annotated frame."""
        t_start = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        self.calibrator.update_frame_size(w, h)

        t_det0 = time.perf_counter()
        detections = self.detector.detect(frame_bgr)
        inference_ms = (time.perf_counter() - t_det0) * 1000.0

        tracks = self.tracker.update(detections)
        new_crossings = self.counter.update(tracks, w, h, self._frame_index)
        object_speeds = self.speed_estimator.update(tracks, timestamp_sec)

        # Exclude both raw detections and tracked boxes so objects don't pollute belt flow
        mask_boxes = [d.bbox for d in detections] + [t.bbox for t in tracks]
        belt_state = self.belt_estimator.update(frame_bgr, timestamp_sec, mask_boxes)

        proc_dt = max(1e-5, time.perf_counter() - t_start)
        self._fps_window.append(1.0 / proc_dt)
        avg_fps = float(sum(self._fps_window) / len(self._fps_window))

        annotated = (
            self._render_hud(
                frame_bgr,
                tracks=tracks,
                object_speeds=object_speeds,
                belt_state=belt_state,
                fps=avg_fps,
                inference_ms=inference_ms,
                frame_index=self._frame_index,
            )
            if render
            else frame_bgr
        )

        result = FrameResult(
            frame_index=self._frame_index,
            timestamp_sec=timestamp_sec,
            processing_fps=avg_fps,
            inference_ms=inference_ms,
            detections=detections,
            tracks=tracks,
            object_speeds=object_speeds,
            belt_state=belt_state,
            new_crossings=new_crossings,
            total_count=self.counter.total_count,
            annotated_frame=annotated,
        )
        self._frame_index += 1
        return result

    def _render_hud(
        self,
        frame_bgr: np.ndarray,
        tracks: List[TrackedObject],
        object_speeds: Dict[int, ObjectSpeedInfo],
        belt_state: BeltSpeedState,
        fps: float,
        inference_ms: float,
        frame_index: int,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # 1. Belt surface ROI and optical flow vectors
        if self.config.display.show_belt_roi:
            poly = self.belt_estimator.get_roi_polygon(w, h)
            overlay = canvas.copy()
            cv2.polylines(overlay, [poly], True, (200, 175, 60), 1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

        if self.config.display.show_belt_vectors and belt_state.flow_vectors:
            for p0, p1 in belt_state.flow_vectors:
                dx = p1[0] - p0[0]
                dy = p1[1] - p0[1]
                tip = (p0[0] + dx * 3, p0[1] + dy * 3)
                cv2.arrowedLine(canvas, p0, tip, (0, 220, 220), 1, cv2.LINE_AA, tipLength=0.35)

        # 2. Virtual counting line with flash on recent crossing
        p1, p2 = self.counter.get_line_pixels(w, h)
        recently_crossed = (frame_index - self.counter.last_crossing_frame) <= 8
        line_color = (50, 255, 130) if recently_crossed else (0, 195, 255)
        line_thickness = 4 if recently_crossed else 2
        cv2.line(canvas, p1, p2, line_color, line_thickness, cv2.LINE_AA)
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        cv2.putText(
            canvas,
            "COUNT LINE",
            (max(8, mid_x - 48), max(28, p1[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            line_color,
            2,
            cv2.LINE_AA,
        )
        # Flow arrow indicator next to counting line
        dir_str = (self.config.counter.direction or "left_to_right").lower()
        arrow_map = {
            "left_to_right": ((mid_x - 22, mid_y), (mid_x + 22, mid_y)),
            "right_to_left": ((mid_x + 22, mid_y), (mid_x - 22, mid_y)),
            "top_to_bottom": ((mid_x, mid_y - 22), (mid_x, mid_y + 22)),
            "bottom_to_top": ((mid_x, mid_y + 22), (mid_x, mid_y - 22)),
        }
        if dir_str in arrow_map:
            a0, a1 = arrow_map[dir_str]
            cv2.arrowedLine(canvas, a0, a1, line_color, 2, cv2.LINE_AA, tipLength=0.35)

        # 3. Tracked objects: boxes, trails, IDs, and individual speeds
        for tr in tracks:
            color = _track_color(tr.track_id)
            x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            if self.config.display.show_trails and len(tr.history) >= 2:
                pts = tr.history[-self.config.display.trail_length :]
                for i in range(1, len(pts)):
                    pt_a = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                    pt_b = (int(round(pts[i][0])), int(round(pts[i][1])))
                    cv2.line(canvas, pt_a, pt_b, color, 2, cv2.LINE_AA)

            thickness = 1 if tr.is_predicted else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            cx, cy = int(round(tr.center[0])), int(round(tr.center[1]))
            cv2.circle(canvas, (cx, cy), 4, color, -1, cv2.LINE_AA)

            spd_info = object_speeds.get(tr.track_id)
            if spd_info is not None:
                fmt = f"{spd_info.speed:.2f}" if spd_info.unit == "m/s" else f"{spd_info.speed:.0f}"
                spd_str = f"{fmt} {spd_info.unit}"
            else:
                spd_str = "0.00"

            conf_str = f" {tr.confidence:.2f}" if self.config.display.show_confidence else ""
            label_top = f"ID #{tr.track_id} {tr.class_name}{conf_str}"
            label_bot = f"{spd_str}"

            (tw1, th1), _ = cv2.getTextSize(label_top, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            (tw2, th2), _ = cv2.getTextSize(label_bot, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            box_w = max(tw1, tw2) + 10
            box_h = th1 + th2 + 12
            by1 = max(56, y1 - box_h - 4)
            cv2.rectangle(canvas, (x1, by1), (min(w - 2, x1 + box_w), by1 + box_h), (20, 24, 30), -1)
            cv2.rectangle(canvas, (x1, by1), (min(w - 2, x1 + box_w), by1 + box_h), color, 1)
            cv2.putText(
                canvas,
                label_top,
                (x1 + 5, by1 + th1 + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                label_bot,
                (x1 + 5, by1 + th1 + th2 + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
                cv2.LINE_AA,
            )

        # 4. Top Industrial Telemetry Header Bar
        bar_h = 54
        hud = canvas.copy()
        cv2.rectangle(hud, (0, 0), (w, bar_h), (16, 20, 28), -1)
        cv2.addWeighted(hud, 0.82, canvas, 0.18, 0, canvas)
        cv2.line(canvas, (0, bar_h), (w, bar_h), (70, 90, 110), 1)

        belt_fmt = (
            f"{belt_state.speed:.2f} {belt_state.unit}"
            if belt_state.unit == "m/s"
            else f"{belt_state.speed:.1f} {belt_state.unit}"
        )
        status_color = (70, 230, 110) if belt_state.status == "RUNNING" else (70, 75, 245)

        col_x = [14, int(w * 0.22), int(w * 0.40), int(w * 0.56), int(w * 0.74), int(w * 0.89)]
        cv2.putText(canvas, "GUARDEX AI", (col_x[0], 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 210, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"CAL: {self.calibrator.state.mode.upper() if self.calibrator.state else 'NONE'}", (col_x[0], 43), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 195, 210), 1, cv2.LINE_AA)

        cv2.putText(canvas, "TOTAL PASSED", (col_x[1], 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 185, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{self.counter.total_count}", (col_x[1], 44), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 255, 160), 2, cv2.LINE_AA)

        cv2.putText(canvas, "TRACKED", (col_x[2], 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 185, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{len(tracks)}", (col_x[2], 44), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 210, 80), 2, cv2.LINE_AA)

        cv2.putText(canvas, "BELT SPEED", (col_x[3], 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 185, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, belt_fmt, (col_x[3], 44), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 245, 255), 2, cv2.LINE_AA)

        cv2.putText(canvas, "CONVEYOR", (col_x[4], 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 185, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, belt_state.status, (col_x[4], 44), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)

        cv2.putText(canvas, "FPS", (col_x[5], 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 185, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{fps:.1f}", (col_x[5], 44), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 235, 250), 2, cv2.LINE_AA)

        # Low-texture warning banner or telemetry footer (bottom-right so camera ID on bottom-left stays clear)
        footer_text = (
            f"LOW BELT TEXTURE ({belt_state.valid_features} pts - {belt_state.method_used})"
            if not belt_state.texture_ok
            else f"Inference: {inference_ms:.1f} ms | Belt pts: {belt_state.valid_features} | Frame: {frame_index}"
        )
        footer_color = (0, 180, 255) if not belt_state.texture_ok else (180, 195, 210)
        (fw, _), _ = cv2.getTextSize(footer_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(
            canvas,
            footer_text,
            (max(14, w - fw - 14), h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            footer_color,
            1,
            cv2.LINE_AA,
        )

        return canvas


def _open_capture(source_str: str) -> Tuple[cv2.VideoCapture, bool]:
    """Open file, webcam index, or RTSP stream; return (cap, is_live)."""
    if source_str.isdigit():
        cap = cv2.VideoCapture(int(source_str))
        return cap, True
    is_live = source_str.lower().startswith(("rtsp://", "http://", "https://"))
    cap = cv2.VideoCapture(source_str)
    return cap, is_live


def run_pipeline(config: AppConfig) -> Dict[str, float]:
    """Run the monitoring loop over configured video source and return summary metrics."""
    cap, is_live = _open_capture(config.source.source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {config.source.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if config.source.fps_override and config.source.fps_override > 0:
        nominal_fps = config.source.fps_override
    elif src_fps and src_fps > 1.0 and src_fps < 240.0:
        nominal_fps = float(src_fps)
    else:
        nominal_fps = 30.0

    pipeline = ConveyorMonitorPipeline(config)
    writer: Optional[cv2.VideoWriter] = None
    csv_file = None
    csv_writer = None

    if config.source.output_metrics_csv:
        csv_path = Path(config.source.output_metrics_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "frame_index",
                "timestamp_sec",
                "fps",
                "inference_ms",
                "total_count",
                "active_tracks",
                "belt_speed",
                "belt_unit",
                "belt_status",
                "belt_features",
                "object_speeds",
            ]
        )

    t0_live = time.perf_counter()
    fps_samples: List[float] = []
    inf_samples: List[float] = []
    belt_speeds: List[float] = []
    frames_processed = 0
    last_total = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if config.source.loop_video and not is_live:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            if config.source.target_width and config.source.target_height:
                if (
                    frame.shape[1] != config.source.target_width
                    or frame.shape[0] != config.source.target_height
                ):
                    frame = cv2.resize(
                        frame,
                        (config.source.target_width, config.source.target_height),
                        interpolation=cv2.INTER_AREA,
                    )

            if is_live:
                ts = time.perf_counter() - t0_live
            else:
                ts = frames_processed / nominal_fps

            res = pipeline.process_frame(frame, timestamp_sec=ts, render=True)
            frames_processed += 1
            last_total = res.total_count
            fps_samples.append(res.processing_fps)
            inf_samples.append(res.inference_ms)
            belt_speeds.append(res.belt_state.speed)

            if writer is None and config.source.output_video_path:
                out_path = Path(config.source.output_video_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                oh, ow = res.annotated_frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, nominal_fps, (ow, oh))

            if writer is not None:
                writer.write(res.annotated_frame)

            if csv_writer is not None:
                spd_summary = "; ".join(
                    f"#{tid}:{info.speed:.3f}" for tid, info in sorted(res.object_speeds.items())
                )
                csv_writer.writerow(
                    [
                        res.frame_index,
                        f"{res.timestamp_sec:.4f}",
                        f"{res.processing_fps:.2f}",
                        f"{res.inference_ms:.2f}",
                        res.total_count,
                        len(res.tracks),
                        f"{res.belt_state.speed:.4f}",
                        res.belt_state.unit,
                        res.belt_state.status,
                        res.belt_state.valid_features,
                        spd_summary,
                    ]
                )

            if config.source.display:
                cv2.imshow(config.display.window_name, res.annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if config.source.max_frames and frames_processed >= config.source.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if config.source.display:
            cv2.destroyAllWindows()

    return {
        "frames_processed": float(frames_processed),
        "total_count": float(last_total),
        "avg_fps": float(np.mean(fps_samples)) if fps_samples else 0.0,
        "avg_inference_ms": float(np.mean(inf_samples)) if inf_samples else 0.0,
        "avg_belt_speed": float(np.mean(belt_speeds)) if belt_speeds else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guardex AI - Real-Time Conveyor Belt Counter & Speed Monitor"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--source", type=str, default=None, help="Video file, webcam index, or RTSP URL")
    parser.add_argument("--output", type=str, default=None, help="Output annotated MP4 path")
    parser.add_argument("--csv", type=str, default=None, help="Output per-frame metrics CSV path")
    parser.add_argument("--model", type=str, default=None, help="YOLO model weights (e.g. yolov8n.pt)")
    parser.add_argument("--device", type=str, default=None, help="Device: auto, cpu, or cuda:0")
    parser.add_argument("--conf", type=float, default=None, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=None, help="YOLO inference size (e.g. 416 or 640)")
    parser.add_argument("--display", action="store_true", help="Force-enable OpenCV preview window")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AppConfig.load_yaml(args.config) if args.config else AppConfig()

    if args.source is not None:
        cfg.source.source = args.source
    if args.output is not None:
        cfg.source.output_video_path = args.output
    if args.csv is not None:
        cfg.source.output_metrics_csv = args.csv
    if args.model is not None:
        cfg.detector.model_path = args.model
    if args.device is not None:
        cfg.detector.device = args.device
    if args.conf is not None:
        cfg.detector.conf_threshold = args.conf
        cfg.tracker.track_high_thresh = args.conf
    if args.imgsz is not None:
        cfg.detector.imgsz = args.imgsz
    if args.display:
        cfg.source.display = True
    if args.no_display:
        cfg.source.display = False
    if args.max_frames is not None:
        cfg.source.max_frames = args.max_frames

    summary = run_pipeline(cfg)
    print(
        f"Processed {int(summary['frames_processed'])} frames | "
        f"Total Count: {int(summary['total_count'])} | "
        f"Avg FPS: {summary['avg_fps']:.2f} | "
        f"Avg Inference: {summary['avg_inference_ms']:.1f} ms"
    )


if __name__ == "__main__":
    main()
