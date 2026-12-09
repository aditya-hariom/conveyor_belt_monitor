# Technical Explanation — Guardex AI Conveyor Belt Monitor

## 1. Problem Overview
Given a fixed off-angle CCTV stream observing a factory conveyor belt, the system outputs three live measurements:
1. Total unique objects crossing a virtual line.
2. Speed of each tracked object (`m/s` when calibrated, `px/s` otherwise).
3. Independent speed and operational state (`RUNNING` / `STOPPED`) of the conveyor belt surface itself.

## 2. How the Solution Works

### A. Detection (`detector.py`)
- **Standard Mode (`backend: "yolo"`)**: Runs `YOLOv8n` down to `low_conf_threshold` (e.g., `0.10–0.12`) so both high- and low-confidence detections reach ByteTrack. Optional `belt_filter_polygon_norm` checks each box's lower-center contact point (`y1 + 0.85 * h`) against the conveyor polygon to reject static factory clutter behind the belt.
- **Hybrid Parcel Mode (`backend: "hybrid"`)**: Fuses YOLO (e.g., `YOLOWorld` prompting `"cardboard box"`, `"parcel"`) with a half-resolution LAB color/luminance + distance-transform watershed detector strictly inside the belt polygon, enabling detection of shrink-wrapped black/blue/white parcels that lack COCO labels.

### B. Multi-Object Tracking (`tracker.py`)
- Implements a self-contained **ByteTrack** pipeline with an 8-state constant-velocity Kalman filter (`[cx, cy, w, h, vx, vy, vw, vh]`).
- Association cost combines `(1 - IoU)` with a normalized center-distance penalty (`distance_cost_weight * d / mean_diag`) solved via `scipy.optimize.linear_sum_assignment`.
- **Two-Stage Matching**: Confirmed tracks first match high-confidence detections; any remaining tracks recently seen match low-confidence detections (handling motion blur and lighting dips), and tracks remain alive for brief detection dropouts (`time_since_update <= 2` exposed smoothly, `max_time_lost = 20`).

### C. Directional Counting (`counter.py`)
- Represents the virtual counting line by normalized endpoints mapped to pixel coordinates.
- Computes signed perpendicular distance and projection along the finite segment. A hysteresis deadband (`hysteresis_px`) prevents jitter near the line from flipping sides, direction is validated via the line normal vector, and `counted_ids` guarantees every track ID is counted at most once.

### D. Calibration & Individual Object Speed (`calibration.py`, `speed_estimator.py`)
- **Spatial Calibration**: Supports 4-point planar homography (`cv2.findHomography`), 2-point scale calibration, or uncalibrated pixel space.
- **Object Speed**: Tracks each ID's `(timestamp_sec, cx, cy)` across a sliding frame window (`window_frames=5–6`), maps endpoints to world meters via `SpatialCalibrator.displacement()`, divides by exact elapsed `dt` (from video FPS or live wall clock), clamps anomalous jumps, and applies Exponential Moving Average (EMA) smoothing.

### E. Independent Belt Speed (`belt_speed.py`)
- Masks out all active detection and track bounding boxes (padded by `object_mask_padding_px`) from the configurable belt ROI polygon so foreground objects never bias belt motion.
- Extracts Shi-Tomasi corners on the remaining belt surface and tracks them with **Forward-Backward PyrLK optical flow**, discarding points with round-trip error `> 2.0 px` or points entering masked object regions.
- Uses **median + MAD outlier rejection** projected along `expected_direction`, mapped through the spatial calibrator to `m/s` (or `px/s`).
- If corners drop below `min_valid_features`, falls back to half-resolution Farneback dense flow and flags `LOW BELT TEXTURE`. A debounced hysteresis state machine transitions between `RUNNING` and `STOPPED`.

## 3. Why These Models & Algorithms Suit Edge Deployment
- **`YOLOv8n` (6.2 MB)**: Lightweight anchor-free single-stage detector running at `30.34 ms` average inference (`17.86 FPS` end-to-end on CPU at `1280×720`, `imgsz=640`) without GPU requirements.
- **Kalman + Hungarian ByteTrack**: Pure NumPy/SciPy matrix operations (`< 1 ms` per frame), avoiding heavy Re-ID neural networks while retaining strong ID stability.
- **Sparse PyrLK Optical Flow**: Tracks ~100–160 corners instead of dense per-pixel flow on every frame (`~2–4 ms`), preserving CPU headroom while maintaining sub-centimeter/second accuracy (`0.0093 m/s` MAE on the calibrated benchmark).

## 4. Practical Challenges & Limitations
- **Featureless / Glossy Belts**: Without surface grain, ribs, cleats, or belt markings, optical flow lacks trackable corners; adding high-contrast fiducial markers on the belt edge or a rotary encoder resolves this in production.
- **Tightly Packed Parcels**: Heavy side-by-side contact across shrink-wrapped parcels can occasionally merge foreground blobs in `belt_surface` mode; fine-tuning `YOLOv8n` on plant-specific parcel annotations provides higher precision and faster CPU FPS (`~20+ FPS`) than open-vocabulary `YOLOWorld`.
- **Single-Plane Homography**: Assumes objects sit near the belt plane; tall cartons viewed at shallow oblique angles experience mild height parallax when speed is measured from bounding-box centers rather than base contact points.
