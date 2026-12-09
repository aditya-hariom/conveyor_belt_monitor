"""Optional Streamlit live monitoring dashboard for Guardex AI Conveyor Belt Monitor."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st

from config import AppConfig
from main import ConveyorMonitorPipeline, _open_capture


st.set_page_config(page_title="Guardex AI - Conveyor Monitor", layout="wide")
st.title("Guardex AI — Real-Time Conveyor Belt Monitor")

with st.sidebar:
    st.header("Stream & Model Settings")
    source_mode = st.selectbox("Source Type", ["Sample / Video Path", "Upload Video", "Webcam / RTSP"])
    if source_mode == "Sample / Video Path":
        source_val = st.text_input("Video Path", value="sample_videos/conveyor_cctv_demo.mp4")
    elif source_mode == "Upload Video":
        uploaded = st.file_uploader("Upload MP4/AVI", type=["mp4", "avi", "mov"])
        source_val = ""
        if uploaded is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
            tmp.write(uploaded.read())
            tmp.close()
            source_val = tmp.name
    else:
        source_val = st.text_input("Webcam Index or RTSP URL", value="0")

    config_path = st.text_input("YAML Config (optional)", value="configs/default_cctv.yaml")
    device = st.selectbox("Device", ["auto", "cpu", "cuda:0"])
    conf = st.slider("Confidence Threshold", 0.15, 0.85, 0.35, 0.05)
    imgsz = st.selectbox("Inference Resolution", [320, 416, 640], index=1)
    run_btn = st.button("Start Monitoring", type="primary")
    stop_btn = st.button("Stop")

col_video, col_metrics = st.columns([3, 1])
video_slot = col_video.empty()
with col_metrics:
    m_count = st.empty()
    m_tracked = st.empty()
    m_belt = st.empty()
    m_status = st.empty()
    m_fps = st.empty()
    m_speeds = st.empty()

if stop_btn:
    st.session_state["running"] = False

if run_btn and source_val:
    st.session_state["running"] = True
    cfg = AppConfig.load_yaml(config_path) if config_path and Path(config_path).exists() else AppConfig()
    cfg.source.source = source_val
    cfg.source.display = False
    cfg.detector.device = device
    cfg.detector.conf_threshold = conf
    cfg.tracker.track_high_thresh = conf
    cfg.detector.imgsz = imgsz

    cap, is_live = _open_capture(cfg.source.source)
    if not cap.isOpened():
        st.error(f"Could not open source: {cfg.source.source}")
    else:
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
        pipeline = ConveyorMonitorPipeline(cfg)
        idx = 0
        t0 = time.perf_counter()
        try:
            while st.session_state.get("running", False):
                ret, frame = cap.read()
                if not ret:
                    break
                if cfg.source.target_width and cfg.source.target_height:
                    frame = cv2.resize(frame, (cfg.source.target_width, cfg.source.target_height))
                ts = (time.perf_counter() - t0) if is_live else (idx / fps_src)
                res = pipeline.process_frame(frame, ts, render=True)
                idx += 1

                rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
                video_slot.image(rgb, channels="RGB", use_container_width=True)

                m_count.metric("Total Objects Passed", res.total_count)
                m_tracked.metric("Active Tracked", len(res.tracks))
                m_belt.metric("Belt Speed", f"{res.belt_state.speed:.2f} {res.belt_state.unit}")
                m_status.metric("Conveyor Status", res.belt_state.status)
                m_fps.metric("Processing FPS", f"{res.processing_fps:.1f}")
                if res.object_speeds:
                    rows = [
                        f"- **ID #{tid}**: {info.speed:.2f} {info.unit}"
                        for tid, info in sorted(res.object_speeds.items())
                    ]
                    m_speeds.markdown("**Object Speeds**\n" + "\n".join(rows))
                else:
                    m_speeds.markdown("**Object Speeds**\n_None active_")
        finally:
            cap.release()
