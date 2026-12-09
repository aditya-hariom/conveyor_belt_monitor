# Plan of Action — Guardex AI Conveyor Belt Monitor

## 1. Problem Decomposition
The factory CCTV monitoring problem splits into four coupled real-time sub-problems on a resource-constrained CPU edge node:
1. **Foreground Object Detection** under industrial lighting changes, motion blur, and touching items.
2. **Persistent Multi-Object Tracking** to preserve IDs across close spacing and 1–2 frame detector dropouts.
3. **Directional Line Counting & Perspective Speed Estimation** without duplicate counts or foreshortening bias.
4. **Independent Belt Surface Speed Estimation** immune to moving foreground objects and able to detect belt slowdowns/stops.

## 2. Implementation Roadmap & Key Design Decisions

| Step | Component | Design Decision | Rationale |
| :--- | :--- | :--- | :--- |
| 1 | `config.py` | Typed dataclasses + YAML serialization | Normalized `[0..1]` ROI/line/calibration coordinates generalize across `640×480`, `1280×720`, and `1920×1080` feeds. |
| 2 | `calibration.py` | Dual `scale` + 4-pt `homography` calibration, graceful `px/s` fallback | Fixed CCTV cameras view belts off-angle; homography corrects perspective foreshortening before speed calculation. |
| 3 | `detector.py` | `YOLOv8n` primary + `belt_surface` / `hybrid` mode + belt polygon contact filter | Keeps CPU inference lightweight (~30 ms for `yolov8n`) while filtering static background clutter behind the belt and supporting unlabeled warehouse parcels. |
| 4 | `tracker.py` | Self-contained 2-stage `ByteTracker` (Kalman + Hungarian IoU/distance cost) | Stage 2 rescues motion-blurred low-confidence detections; center-distance term prevents ID swaps on touching objects. |
| 5 | `counter.py` | Signed cross-product + segment projection + hysteresis deadband + `counted_ids` set | Guarantees single-count directional accuracy even if an object jitters on the counting line. |
| 6 | `speed_estimator.py` | Sliding-window displacement over real timestamps + EMA smoothing | Suppresses bounding-box jitter while remaining independent of processing frame rate. |
| 7 | `belt_speed.py` | Masked Shi-Tomasi + Forward-Backward PyrLK optical flow + MAD outlier filter + Farneback fallback | Excludes object boxes from belt texture tracking; debounced state machine cleanly switches `RUNNING` ↔ `STOPPED`. |
| 8 | `main.py` / `dashboard.py` | Industrial CCTV HUD + CSV telemetry + optional Streamlit UI | Supports video files, webcams, RTSP streams, and headless batch evaluation. |
| 9 | Validation | Unit tests (`pytest`) + ground-truth synthetic CCTV video + real warehouse parcel video | Verifies both controlled ground-truth error bounds and real-world generalization without fabricated metrics. |
