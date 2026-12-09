"""Evaluate pipeline outputs (CSV + processed video) against ground-truth JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np


def evaluate(
    gt_json_path: Path,
    metrics_csv_path: Path,
    processed_video_path: Path,
    sample_frames_dir: Path,
) -> dict:
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    rows = []
    with open(metrics_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    gt_frames = gt["frames"]
    n = min(len(rows), len(gt_frames))

    belt_errors = []
    status_matches = 0
    obj_speed_errors = []
    fps_vals = []
    inf_vals = []

    for i in range(n):
        row = rows[i]
        gf = gt_frames[i]

        pred_belt = float(row["belt_speed"])
        true_belt = float(gf["belt_speed_mps"])
        belt_errors.append(abs(pred_belt - true_belt))

        if row["belt_status"] == gf["belt_status"]:
            status_matches += 1

        fps_vals.append(float(row["fps"]))
        inf_vals.append(float(row["inference_ms"]))

        # Parse "#id:speed; #id:speed"
        raw_objs = row["object_speeds"].strip()
        if raw_objs and gf["objects"]:
            pred_speeds = []
            for tok in raw_objs.split(";"):
                tok = tok.strip()
                if ":" in tok:
                    val = float(tok.split(":")[1])
                    if val > 0.0:
                        pred_speeds.append(val)
            if pred_speeds and true_belt > 0.05:
                mean_pred = float(np.mean(pred_speeds))
                obj_speed_errors.append(abs(mean_pred - true_belt))

    pred_final_count = int(rows[-1]["total_count"]) if rows else 0
    gt_final_count = int(gt["gt_total_count"])

    # Extract 4 key sample frames from processed video for visual inspection
    sample_frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(processed_video_path))
    target_indices = [
        int(n * 0.12),  # early single object
        int(n * 0.25),  # touching pair
        int(n * 0.42),  # conveyor stopped
        int(n * 0.72),  # dimmed lighting + touching pair
    ]
    saved_frames = []
    for idx in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            out_img = sample_frames_dir / f"frame_{idx:04d}.jpg"
            cv2.imwrite(str(out_img), frame)
            saved_frames.append(str(out_img))
    cap.release()

    metrics = {
        "frames_evaluated": n,
        "gt_total_count": gt_final_count,
        "predicted_total_count": pred_final_count,
        "count_error": pred_final_count - gt_final_count,
        "belt_speed_mae_mps": float(np.mean(belt_errors)) if belt_errors else 0.0,
        "belt_status_accuracy_pct": (100.0 * status_matches / n) if n else 0.0,
        "object_speed_mae_mps": float(np.mean(obj_speed_errors)) if obj_speed_errors else 0.0,
        "avg_fps": float(np.mean(fps_vals)) if fps_vals else 0.0,
        "avg_inference_ms": float(np.mean(inf_vals)) if inf_vals else 0.0,
        "saved_sample_frames": saved_frames,
    }
    return metrics


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    report = evaluate(
        gt_json_path=base / "sample_videos" / "conveyor_cctv_ground_truth.json",
        metrics_csv_path=base / "outputs" / "demo_metrics.csv",
        processed_video_path=base / "outputs" / "demo_processed.mp4",
        sample_frames_dir=base / "outputs" / "sample_frames",
    )
    print(json.dumps(report, indent=2))
