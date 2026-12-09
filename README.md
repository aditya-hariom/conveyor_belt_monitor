# Guardex AI — Real-Time Conveyor Belt Counter & Speed Monitor

A lightweight, modular computer-vision pipeline for industrial CCTV monitoring of conveyor belts. Given a standard fixed-camera video stream (recorded file, webcam, or RTSP NVR feed), the system computes three operational metrics in real time on CPU (with optional CUDA GPU acceleration):

1. **Cumulative Object Count** — unique objects crossing a directional virtual counting line without duplicate counts.
2. **Individual Object Speed** — per-object speed in `m/s` (calibrated via 4-point perspective homography or 2-point scale) or `px/s` (uncalibrated), with temporal smoothing.
3. **Independent Conveyor Belt Speed & Status** — belt surface motion estimated via masked optical flow (independent of foreground objects) with debounced `RUNNING` / `STOPPED` state detection.

---

## Project Structure

```text
conveyor_belt_monitor/
├── main.py                     # End-to-end ConveyorMonitorPipeline, HUD renderer, CLI runner
├── detector.py                 # YOLOv8n / YOLOWorld / belt-surface hybrid detector
├── tracker.py                  # Two-stage ByteTrack multi-object tracker with Kalman filter
├── counter.py                  # Directional virtual line counter with hysteresis & anti-duplication
├── speed_estimator.py          # Windowed, temporally smoothed per-object speed estimator
├── belt_speed.py               # Independent belt optical flow speed & RUNNING/STOPPED detector
├── calibration.py              # Spatial calibration (none, 2-pt scale, 4-pt homography)
├── config.py                   # Typed YAML/JSON configuration dataclasses
├── dashboard.py                # Optional Streamlit live monitoring dashboard
├── generate_demo_video.py      # Reproducible CCTV synthetic video & ground-truth generator
├── evaluate_accuracy.py        # Ground-truth evaluation & sample-frame extraction utility
├── requirements.txt            # Python dependencies
├── README.md
├── configs/
│   ├── default_cctv.yaml       # Calibrated config for sample_videos/conveyor_cctv_demo.mp4
│   └── real_conveyor.yaml      # Hybrid config for sample_videos/real_conveyor.mp4
├── assets/                     # Factory conveyor background & extracted object sprites
├── sample_videos/              # Input test videos & ground-truth JSON
├── outputs/                    # Processed MP4s, CSV telemetry, and sample frames
├── tests/                      # Pytest suite covering tracking, counting, speed, and belt flow
└── docs/
    ├── PLAN_OF_ACTION.md       # Technical execution plan & design decisions
    └── TECHNICAL_EXPLANATION.md
```

---

## Architecture

```text
Video / Webcam / RTSP Frame (BGR)
        │
        ├──────────────────────────────────────────────────────┐
        ▼                                                      ▼
[ObjectDetector] (detector.py)                       [ConveyorBeltSpeedEstimator] (belt_speed.py)
  • YOLOv8n (or hybrid belt-surface)                   • Belt polygon ROI minus expanded object boxes
  • Low-conf pass for ByteTrack Stage 2                • Shi-Tomasi corners + Forward-Backward PyrLK flow
        │                                              • MAD outlier rejection + Farneback fallback
        ▼                                              • Debounced RUNNING / STOPPED state machine
[ByteTracker] (tracker.py)                                     │
  • 8-state Kalman filter [cx,cy,w,h,vx,vy,vw,vh]              │
  • Stage 1: High-conf Hungarian match (IoU + dist)            │
  • Stage 2: Low-conf recovery for blur/occlusion              │
        │                                                      │
        ├───────────────────────────┐                          │
        ▼                           ▼                          │
[LineCounter]               [ObjectSpeedEstimator]             │
  • Signed cross-product      • Sliding window dt (sec)        │
  • Hysteresis deadband       • Homography/scale mapping ◄─────┴── [SpatialCalibrator] (calibration.py)
  • One-time ID lock          • EMA smoothing + clamp
        │                           │
        └───────────────┬───────────┘
                        ▼
             Industrial CCTV HUD + CSV / MP4 Output (main.py / dashboard.py)
```

---

## Technologies Used

- **Python 3.12** (`ultralytics`, `opencv-python`, `numpy`, `scipy`, `PyYAML`, `pytest`, `streamlit`)
- **Object Detection**: `YOLOv8n` (`yolov8n.pt`) for standard COCO items; optional `hybrid` mode combining `YOLOWorld` (`yolov8s-worldv2.pt`) + downscaled LAB belt-surface watershed segmentation for unlabeled factory parcels/boxes.
- **Multi-Object Tracking**: Custom self-contained **ByteTrack** (`ByteTracker`) using a constant-velocity Kalman filter and `scipy.optimize.linear_sum_assignment` with combined IoU + normalized center-distance cost.
- **Belt Speed Estimation**: **Forward-Backward Lucas-Kanade Optical Flow** (`cv2.calcOpticalFlowPyrLK`) over Shi-Tomasi corners (`cv2.goodFeaturesToTrack`) inside an object-masked belt ROI, with **Farneback dense optical flow** fallback when texture/corner counts drop.

---

## Installation

Using `uv` (recommended) or `pip` with Python 3.11 / 3.12:

```powershell
cd conveyor_belt_monitor
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

> **Optional GPU Support**: Installing `ultralytics` on Windows/Linux pulls CPU PyTorch by default. To enable CUDA acceleration on NVIDIA GPUs, install the matching CUDA PyTorch wheel from pytorch.org and set `detector.device: "cuda:0"` (or `"auto"`).

---

## Execution

### 1. Run on the Calibrated CCTV Benchmark Video (Headless + Save Outputs)

```powershell
python main.py --config configs/default_cctv.yaml --no-display
```

### 2. Run on the Real Warehouse Parcel Video

```powershell
python main.py --config configs/real_conveyor.yaml --no-display
```

### 3. Run on a Webcam, Custom Video, or RTSP CCTV Stream

```powershell
# Webcam 0
python main.py --source 0 --conf 0.35 --imgsz 416

# RTSP CCTV camera
python main.py --source "rtsp://user:pass@192.168.1.50:554/stream1" --config configs/default_cctv.yaml
```

### 4. Optional Streamlit Live Monitoring UI

```powershell
streamlit run dashboard.py
```

---

## Configuration & Camera Calibration

All parameters live in YAML config files ([`configs/default_cctv.yaml`](file:///d:/AI_ML/dec/assigment/conveyor_belt_monitor/configs/default_cctv.yaml) and [`configs/real_conveyor.yaml`](file:///d:/AI_ML/dec/assigment/conveyor_belt_monitor/configs/real_conveyor.yaml)).

### Calibration Modes (`calibration.mode`)

| Mode | When to Use | Output Unit |
| :--- | :--- | :--- |
| `"homography"` | Fixed off-angle CCTV camera where perspective foreshortening changes apparent pixel speed across the belt. Map 4 normalized belt corners to known `(X_m, Y_m)` meter coordinates. | `m/s` |
| `"scale"` | Near-overhead camera. Specify two normalized points and `scale_known_distance_m` (e.g., belt width or two tape marks). | `m/s` |
| `"none"` | Quick setup without physical measurements. | `px/s` |

---

## Testing, Validation Methodology, and Observed Results

### Unit Tests (`pytest`)

Run the 10-test unit suite covering tracking persistence, touching objects, 2-frame detection dropout recovery, directional counting, duplicate-count prevention, uncalibrated `px/s`, 4-point perspective homography speed accuracy, independent belt flow with counter-moving objects, belt stop/restart transitions, and low-texture detection:

```powershell
pytest -v
```

**Observed result**: `10 passed in 1.29s`.

### End-to-End Quantitative Validation (CPU Execution)

We evaluated [`sample_videos/conveyor_cctv_demo.mp4`](file:///d:/AI_ML/dec/assigment/conveyor_belt_monitor/sample_videos/conveyor_cctv_demo.mp4) (660 frames, 1280×720 @ 30 fps, containing touching objects, uneven spacing, a 3-second belt stop + restart, and dimmed lighting) against [`sample_videos/conveyor_cctv_ground_truth.json`](file:///d:/AI_ML/dec/assigment/conveyor_belt_monitor/sample_videos/conveyor_cctv_ground_truth.json) using [`evaluate_accuracy.py`](file:///d:/AI_ML/dec/assigment/conveyor_belt_monitor/evaluate_accuracy.py):

- **Counting**: Predicted `10` vs Ground Truth `11` (1 missed crossing due to low-confidence cup frames; zero duplicate counts).
- **Individual Object Speed MAE**: `0.0298 m/s` (~3.0 cm/s).
- **Conveyor Belt Speed MAE**: `0.0093 m/s` (< 1.0 cm/s).
- **Conveyor Status (`RUNNING` / `STOPPED`) Accuracy**: `98.03%` across 660 frames (including deceleration, stop, and restart).
- **CPU Processing Speed**: `17.86 FPS` average (`30.34 ms` average YOLO inference at `imgsz=640`, 1280×720 input, CPU PyTorch).

We also processed the real warehouse parcel video [`sample_videos/real_conveyor.mp4`](file:///d:/AI_ML/dec/assigment/conveyor_belt_monitor/sample_videos/real_conveyor.mp4) (`607` frames, 1920×1080 resized to 1280×720) using `configs/real_conveyor.yaml` (`hybrid` backend):

- **Counted Parcels**: `8` parcels crossed the line.
- **CPU Processing Speed**: `10.01 FPS` average (`67.3 ms` average inference combining `YOLOWorld` + downscaled LAB belt-surface watershed).
- *Note on real video calibration*: Since the uploaded stock clip contains no physical fiducial ruler, `configs/real_conveyor.yaml` uses an estimated `2.40m × 0.60m` reference belt plane; physical `m/s` values on that clip are proportional estimates until measured on-site.

---

## Limitations & Failure Modes

1. **Insufficient Belt Texture**: A uniform, glossy, spotless belt with no seams, ribs, or wear produces fewer than `min_valid_features` (8) Shi-Tomasi corners. The system flags `LOW BELT TEXTURE` on the HUD and switches to Farneback dense optical flow fallback, though truly textureless surfaces remain fundamentally unobservable via optical flow without belt markings or an encoder.
2. **Pretrained COCO Class Coverage**: Stock `yolov8n.pt` detects COCO classes (bottles, cups, produce, suitcases) reliably, not generic brown cardboard cartons. For custom warehouse parcels, use `hybrid` mode (`YOLOWorld` + belt-surface segmentation) or fine-tune `yolov8n` on factory parcel data for maximum CPU FPS.
3. **Dense Side-by-Side Touching / Merged Foreground Blobs**: Under heavy packing where boxes touch tightly without visible seams, watershed splitting or low-confidence detection can occasionally merge or split boxes across frames.
4. **Planar Homography Assumption**: 4-point homography maps the belt surface plane (`Z = 0`). For very tall objects viewed at steep oblique angles, tracking the bounding-box center rather than the base contact point introduces minor parallax shift.
