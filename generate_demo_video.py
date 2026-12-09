"""Generate realistic CCTV-style conveyor belt test footage with exact ground-truth telemetry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from config import AppConfig


@dataclass
class ScheduledObject:
    """Ground-truth object placed on the conveyor belt."""

    obj_id: int
    sprite_name: str  # "bottle", "cup", "orange"
    x_m: float  # Position along belt in meters
    y_m: float  # Lateral position across belt in meters [0.08..0.52]
    scale_m: float  # Physical height scale
    slip_factor: float = 1.0  # 1.0 = moves with belt; >1 or <1 simulates independent slip
    counted_gt: bool = False


def extract_sprites(sheet_path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract clean BGR + alpha masks for bottle, cup, and orange from objects_sheet.jpg."""
    img = cv2.imread(str(sheet_path))
    if img is None:
        raise FileNotFoundError(f"Could not read {sheet_path}")
    h, w = img.shape[:2]

    # Slice into 3 horizontal thirds corresponding to bottle, cup, orange
    slices = {
        "bottle": img[:, : int(w * 0.36)],
        "cup": img[:, int(w * 0.36) : int(w * 0.68)],
        "orange": img[:, int(w * 0.68) :],
    }

    sprites: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, crop in slices.items():
        ch, cw = crop.shape[:2]
        # Floodfill pure-white background from corners with FIXED_RANGE so interior shading stays intact
        ff = crop.copy()
        mask = np.zeros((ch + 2, cw + 2), np.uint8)
        # Clear bottle needs tight tolerance; opaque cup/orange can remove soft paper shadow
        lo_diff = (16, 16, 16) if name == "bottle" else (42, 42, 42)
        up_diff = (12, 12, 12)
        flags = 4 | (255 << 8) | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY
        for seed in [(2, 2), (cw - 3, 2), (2, ch - 3), (cw - 3, ch - 3)]:
            cv2.floodFill(ff, mask, seed, (0, 255, 0), lo_diff, up_diff, flags=flags)

        bg_mask = mask[1:-1, 1:-1] == 255
        if name in ("cup", "orange"):
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            # Clear white interior holes (e.g. inside mug handle) and paper rim shadows
            white_paper = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 195)
            bg_mask = bg_mask | white_paper
        # Keep only largest connected foreground component in each slice
        fg_raw = (~bg_mask).astype(np.uint8) * 255
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_raw, connectivity=8)
        fg_mask = np.zeros_like(fg_raw)
        if num_labels > 1:
            best_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            fg_mask[labels == best_label] = 255

        # Erode 1px to remove bright anti-aliased edge halo against dark belt
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.erode(fg_mask, kernel, iterations=1)
        fg_mask = cv2.GaussianBlur(fg_mask, (3, 3), 0)

        # Tight bounding box around foreground
        ys, xs = np.where(fg_mask > 20)
        y1, y2 = max(0, int(ys.min()) - 2), min(ch, int(ys.max()) + 3)
        x1, x2 = max(0, int(xs.min()) - 2), min(cw, int(xs.max()) + 3)

        bgr_tight = crop[y1:y2, x1:x2]
        alpha_tight = fg_mask[y1:y2, x1:x2].astype(np.float32) / 255.0
        sprites[name] = (bgr_tight, alpha_tight)

    return sprites


def _belt_schedule(t_sec: float) -> float:
    """Piecewise belt speed profile (m/s): running -> slowdown -> stop -> restart -> fast."""
    if t_sec < 6.0:
        return 0.45
    if t_sec < 7.5:
        # Smooth deceleration 0.45 -> 0.0
        u = (t_sec - 6.0) / 1.5
        return 0.45 * (1.0 - u)
    if t_sec < 10.5:
        # Completely stopped for 3 seconds
        return 0.0
    if t_sec < 12.0:
        # Smooth acceleration 0.0 -> 0.55
        u = (t_sec - 10.5) / 1.5
        return 0.55 * u
    return 0.55


def _lighting_gain(t_sec: float) -> Tuple[float, float]:
    """Simulate realistic factory overhead lighting shift (gain, bias)."""
    # Gradual dimming + slight warm industrial lamp flicker around t=13..16s
    if 13.0 <= t_sec <= 16.5:
        phase = (t_sec - 13.0) / 3.5
        gain = 0.72 + 0.06 * np.sin(phase * np.pi * 6.0)
        return float(gain), -6.0
    return 1.0, 0.0


def generate_cctv_video(
    output_video_path: Path,
    ground_truth_path: Path,
    config_output_path: Path,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    duration_sec: float = 22.0,
) -> dict:
    """Render realistic CCTV-style conveyor video and save calibrated config + GT."""
    base_dir = Path(__file__).resolve().parent
    bg_raw = cv2.imread(str(base_dir / "assets" / "factory_conveyor_bg.jpg"))
    if bg_raw is None:
        raise FileNotFoundError("Missing assets/factory_conveyor_bg.jpg")
    bg_base = cv2.resize(bg_raw, (width, height), interpolation=cv2.INTER_AREA)
    sprites = extract_sprites(base_dir / "assets" / "objects_sheet.jpg")

    # Exact belt surface trapezoid in normalized coordinates matching factory_conveyor_bg.jpg
    belt_quad_norm = [
        (0.090, 0.405),  # top-left
        (0.910, 0.405),  # top-right
        (0.985, 0.585),  # bottom-right
        (0.015, 0.585),  # bottom-left
    ]
    belt_quad_px = np.array(
        [[x * width, y * height] for x, y in belt_quad_norm], dtype=np.float32
    )
    # Physical dimensions of visible belt window: 2.40m long x 0.60m wide
    world_length_m = 2.40
    world_width_m = 0.60
    world_quad_m = np.array(
        [
            [0.0, 0.0],
            [world_length_m, 0.0],
            [world_length_m, world_width_m],
            [0.0, world_width_m],
        ],
        dtype=np.float32,
    )
    H_world_to_img, _ = cv2.findHomography(world_quad_m, belt_quad_px)

    # Create seamless textured belt strip from the actual background belt crop
    belt_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(belt_mask, [belt_quad_px.astype(np.int32)], 255)

    # Unwarp the original belt image into a top-down rectangular texture (960 x 240 px)
    tex_w, tex_h = 960, 240
    tex_dst = np.array(
        [[0, 0], [tex_w, 0], [tex_w, tex_h], [0, tex_h]], dtype=np.float32
    )
    H_img_to_tex, _ = cv2.findHomography(belt_quad_px, tex_dst)
    belt_tex = cv2.warpPerspective(bg_base, H_img_to_tex, (tex_w, tex_h))
    # Enhance subtle realistic rubber seams/cleats & surface grain so optical flow tracks clearly
    rng = np.random.default_rng(123)
    grain = rng.normal(0, 4.5, size=(tex_h, tex_w, 3)).astype(np.float32)
    belt_tex_f = np.clip(belt_tex.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    for seam_x in range(0, tex_w, 80):
        cv2.line(belt_tex_f, (seam_x, 0), (seam_x, tex_h), (48, 50, 54), 2)
        cv2.line(belt_tex_f, (seam_x + 2, 0), (seam_x + 2, tex_h), (92, 95, 100), 1)
    # Make horizontal ends blend seamlessly when scrolled
    belt_tex_f[:, -4:] = belt_tex_f[:, :4]
    H_tex_to_img, _ = cv2.findHomography(tex_dst, belt_quad_px)

    # Counting line at x_m = 1.25m (near middle-right of belt)
    count_line_x_m = 1.25
    p_line_top = cv2.perspectiveTransform(
        np.array([[[count_line_x_m, 0.0]]], dtype=np.float32), H_world_to_img
    )[0, 0]
    p_line_bot = cv2.perspectiveTransform(
        np.array([[[count_line_x_m, world_width_m]]], dtype=np.float32), H_world_to_img
    )[0, 0]

    # Schedule diverse objects: single, uneven spacing, touching pairs, slip variation
    # Trigger spawns by belt travel distance or entry time
    spawn_events = [
        (0.2, "bottle", 0.30, 1.00),
        (1.6, "cup", 0.25, 1.00),
        (2.9, "orange", 0.36, 1.00),
        # Touching pair! Bottle + Cup close together along belt
        (4.3, "bottle", 0.28, 1.00),
        (4.65, "cup", 0.30, 1.00),
        # Objects arriving right before/during stop & restart
        (6.2, "orange", 0.32, 1.00),
        (11.5, "bottle", 0.22, 1.00),
        (13.2, "cup", 0.38, 1.00),
        # Touching pair during dimmed lighting
        (15.0, "orange", 0.27, 1.00),
        (15.35, "bottle", 0.29, 1.00),
        (17.5, "cup", 0.32, 1.00),
    ]
    spawned_flags = [False] * len(spawn_events)
    active_objs: List[ScheduledObject] = []
    next_obj_id = 1

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    total_frames = int(round(duration_sec * fps))
    dt = 1.0 / fps
    belt_offset_m = 0.0
    gt_frames = []
    gt_total_counted = 0

    for f_idx in range(total_frames):
        t_sec = f_idx * dt
        v_belt = _belt_schedule(t_sec)
        belt_offset_m += v_belt * dt

        # Spawn scheduled objects
        for s_idx, (t_spawn, sp_name, y_m, slip) in enumerate(spawn_events):
            if not spawned_flags[s_idx] and t_sec >= t_spawn:
                spawned_flags[s_idx] = True
                active_objs.append(
                    ScheduledObject(
                        obj_id=next_obj_id,
                        sprite_name=sp_name,
                        x_m=0.06,
                        y_m=y_m,
                        scale_m=1.0,
                        slip_factor=slip,
                    )
                )
                next_obj_id += 1

        # Advance objects
        for obj in active_objs:
            prev_x = obj.x_m
            obj.x_m += v_belt * obj.slip_factor * dt
            if not obj.counted_gt and prev_x <= count_line_x_m < obj.x_m:
                obj.counted_gt = True
                gt_total_counted += 1

        active_objs = [o for o in active_objs if o.x_m <= world_length_m - 0.04]

        # Render scrolled belt texture onto background with smooth sub-pixel wrap
        shift_px = ((belt_offset_m / world_length_m) * tex_w) % tex_w
        M_shift = np.float32([[1.0, 0.0, shift_px], [0.0, 1.0, 0.0]])
        scrolled_tex = cv2.warpAffine(
            belt_tex_f,
            M_shift,
            (tex_w, tex_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        warped_belt = cv2.warpPerspective(scrolled_tex, H_tex_to_img, (width, height))

        frame = bg_base.copy()
        frame[belt_mask > 0] = warped_belt[belt_mask > 0]

        # Depth-sort objects back-to-front (smaller y_m first)
        active_objs_sorted = sorted(active_objs, key=lambda o: o.y_m)
        frame_gt_objs = []

        for obj in active_objs_sorted:
            bgr_sp, alpha_sp = sprites[obj.sprite_name]
            sh_sp, sw_sp = bgr_sp.shape[:2]

            # Project bottom-center anchor on the belt surface
            anchor = cv2.perspectiveTransform(
                np.array([[[obj.x_m, obj.y_m]]], dtype=np.float32), H_world_to_img
            )[0, 0]
            ax, ay = float(anchor[0]), float(anchor[1])

            # Perspective scale factor (objects closer to front y_m=0.6 appear slightly larger)
            persp = 0.85 + 0.25 * (obj.y_m / world_width_m)
            base_target_h = {"bottle": 122, "cup": 102, "orange": 74}[obj.sprite_name]
            target_h = max(24, int(round(base_target_h * persp)))
            target_w = max(20, int(round(sw_sp * (target_h / sh_sp))))

            sp_resized = cv2.resize(bgr_sp, (target_w, target_h), interpolation=cv2.INTER_AREA)
            al_resized = cv2.resize(alpha_sp, (target_w, target_h), interpolation=cv2.INTER_AREA)

            # Subtle motion blur when moving fast
            if v_belt > 0.35:
                sp_resized = cv2.GaussianBlur(sp_resized, (3, 1), 0)

            x1 = int(round(ax - target_w * 0.5))
            y1 = int(round(ay - target_h * 0.88))
            x2 = x1 + target_w
            y2 = y1 + target_h

            # Soft cast shadow beneath object base
            shadow_overlay = frame.copy()
            cv2.ellipse(
                shadow_overlay,
                (int(round(ax + 6)), int(round(ay + 2))),
                (max(8, int(target_w * 0.42)), max(4, int(target_h * 0.14))),
                0,
                0,
                360,
                (15, 15, 18),
                -1,
            )
            cv2.addWeighted(shadow_overlay, 0.35, frame, 0.65, 0, frame)

            # Alpha blend clipped to frame bounds
            fx1, fy1 = max(0, x1), max(0, y1)
            fx2, fy2 = min(width, x2), min(height, y2)
            if fx2 > fx1 and fy2 > fy1:
                sx1, sy1 = fx1 - x1, fy1 - y1
                sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)
                al = al_resized[sy1:sy2, sx1:sx2, None]
                roi = frame[fy1:fy2, fx1:fx2].astype(np.float32)
                fg = sp_resized[sy1:sy2, sx1:sx2].astype(np.float32)
                blended = al * fg + (1.0 - al) * roi
                frame[fy1:fy2, fx1:fx2] = np.clip(blended, 0, 255).astype(np.uint8)

            frame_gt_objs.append(
                {
                    "id": obj.obj_id,
                    "class": obj.sprite_name,
                    "x_m": round(obj.x_m, 4),
                    "y_m": round(obj.y_m, 4),
                    "speed_mps": round(v_belt * obj.slip_factor, 4),
                }
            )

        # Apply simulated industrial lighting shift & subtle CCTV grain
        gain, bias = _lighting_gain(t_sec)
        if gain != 1.0 or bias != 0.0:
            frame = np.clip(frame.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

        noise = rng.normal(0, 1.8, size=(height, width, 3)).astype(np.float32)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # Subtle CCTV camera header watermark (like real industrial NVR)
        cv2.putText(
            frame,
            f"CAM-04 LINE-B  t={t_sec:05.2f}s",
            (18, height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (215, 220, 225),
            1,
            cv2.LINE_AA,
        )

        writer.write(frame)
        gt_frames.append(
            {
                "frame_index": f_idx,
                "timestamp_sec": round(t_sec, 4),
                "belt_speed_mps": round(v_belt, 4),
                "belt_status": "RUNNING" if v_belt > 0.03 else "STOPPED",
                "gt_total_count": gt_total_counted,
                "objects": frame_gt_objs,
            }
        )

    writer.release()

    # Save matching calibrated AppConfig YAML
    cfg = AppConfig()
    cfg.source.source = "sample_videos/conveyor_cctv_demo.mp4"
    cfg.source.target_width = width
    cfg.source.target_height = height
    cfg.source.output_video_path = "outputs/demo_processed.mp4"
    cfg.source.output_metrics_csv = "outputs/demo_metrics.csv"
    cfg.detector.backend = "yolo"
    cfg.detector.conf_threshold = 0.20
    cfg.detector.low_conf_threshold = 0.10
    cfg.detector.imgsz = 640
    # Restrict YOLO to bottle(39), cup(41), apple(47), orange(49)
    cfg.detector.classes = [39, 41, 47, 49]
    cfg.detector.roi_normalized = (0.0, 0.22, 1.0, 0.68)
    cfg.detector.belt_filter_polygon_norm = belt_quad_norm
    cfg.tracker.track_high_thresh = 0.20
    cfg.tracker.track_low_thresh = 0.10
    cfg.tracker.new_track_thresh = 0.22
    cfg.tracker.min_hits_to_confirm = 2
    cfg.counter.line_p1_norm = (float(p_line_top[0] / width), 0.34)
    cfg.counter.line_p2_norm = (float(p_line_bot[0] / width), 0.64)
    cfg.counter.direction = "left_to_right"
    cfg.calibration.mode = "homography"
    cfg.calibration.homography_image_points_norm = belt_quad_norm
    cfg.calibration.homography_world_points_m = [
        (0.0, 0.0),
        (world_length_m, 0.0),
        (world_length_m, world_width_m),
        (0.0, world_width_m),
    ]
    cfg.belt_speed.roi_polygon_norm = [
        (0.09, 0.42),
        (0.91, 0.42),
        (0.96, 0.57),
        (0.04, 0.57),
    ]
    cfg.belt_speed.expected_direction = (1.0, 0.0)
    cfg.save_yaml(config_output_path)

    gt_summary = {
        "video_path": str(output_video_path),
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "gt_total_count": gt_total_counted,
        "total_spawned": len(spawn_events),
        "frames": gt_frames,
    }
    ground_truth_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ground_truth_path, "w", encoding="utf-8") as f:
        json.dump(gt_summary, f, indent=2)

    return gt_summary


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    summary = generate_cctv_video(
        output_video_path=base / "sample_videos" / "conveyor_cctv_demo.mp4",
        ground_truth_path=base / "sample_videos" / "conveyor_cctv_ground_truth.json",
        config_output_path=base / "configs" / "default_cctv.yaml",
    )
    print(
        f"Generated {summary['total_frames']} frames | "
        f"Spawned: {summary['total_spawned']} | "
        f"GT Crossings: {summary['gt_total_count']}"
    )
