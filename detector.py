"""Lightweight YOLOv8n object detector with edge optimizations and ROI support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import logging

import cv2
import numpy as np

from config import DetectorConfig

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single object detection result in full-frame pixel coordinates."""

    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class ObjectDetector:
    """YOLOv8n wrapper with optional belt-surface foreground hybrid detection for edge streams."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.backend = (config.backend or "yolo").lower().strip()
        self.device = self._resolve_device(config.device)
        self.model = None
        self.class_names: dict[int, str] = {}
        if self.backend in ("yolo", "hybrid"):
            self.model = self._load_model(config.model_path, config.custom_classes)
            self.class_names = getattr(self.model, "names", {}) or {}
        self._belt_mask_cache: Optional[np.ndarray] = None
        self._belt_mask_shape: Optional[Tuple[int, int]] = None

    @staticmethod
    def _resolve_device(requested: str) -> str:
        req = (requested or "auto").lower().strip()
        if req == "auto":
            try:
                import torch

                if torch.cuda.is_available():
                    return "cuda:0"
            except Exception:
                pass
            return "cpu"
        return req

    @staticmethod
    def _load_model(model_path: str, custom_classes: Optional[List[str]] = None):
        if custom_classes:
            from ultralytics import YOLOWorld

            logger.info("Loading YOLOWorld model from %s with classes %s", model_path, custom_classes)
            model = YOLOWorld(model_path)
            model.set_classes(custom_classes)
            return model

        from ultralytics import YOLO

        logger.info("Loading YOLO model from %s", model_path)
        return YOLO(model_path)

    def _compute_roi_crop(
        self, frame_w: int, frame_h: int
    ) -> Optional[Tuple[int, int, int, int]]:
        roi = self.config.roi_normalized
        if roi is None:
            return None
        x1 = max(0, min(frame_w - 1, int(round(roi[0] * frame_w))))
        y1 = max(0, min(frame_h - 1, int(round(roi[1] * frame_h))))
        x2 = max(x1 + 1, min(frame_w, int(round(roi[2] * frame_w))))
        y2 = max(y1 + 1, min(frame_h, int(round(roi[3] * frame_h))))
        return (x1, y1, x2, y2)

    def _get_belt_mask(self, w: int, h: int) -> np.ndarray:
        if self._belt_mask_cache is not None and self._belt_mask_shape == (h, w):
            return self._belt_mask_cache
        mask = np.zeros((h, w), dtype=np.uint8)
        if self.config.belt_filter_polygon_norm:
            poly = np.array(
                [[int(round(x * w)), int(round(y * h))] for x, y in self.config.belt_filter_polygon_norm],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [poly], 255)
        else:
            mask[:, :] = 255
        self._belt_mask_cache = mask
        self._belt_mask_shape = (h, w)
        return mask

    def _detect_belt_surface(self, frame: np.ndarray) -> List[Detection]:
        """Detect foreground parcels on a belt surface via downscaled LAB chroma/luminance distance + watershed."""
        h, w = frame.shape[:2]
        belt_mask_full = self._get_belt_mask(w, h)
        scale = 0.5 if max(w, h) >= 900 else 1.0
        sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if scale != 1.0 else frame
        belt_mask = (
            cv2.resize(belt_mask_full, (sw, sh), interpolation=cv2.INTER_NEAREST)
            if scale != 1.0
            else belt_mask_full
        )

        ys, xs = np.where(belt_mask > 0)
        if len(xs) < 100:
            return []

        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        belt_pixels = lab[ys, xs]
        chroma_dist = np.hypot(belt_pixels[:, 1] - 128.0, belt_pixels[:, 2] - 128.0)
        neutral = belt_pixels[chroma_dist < np.percentile(chroma_dist, 55)]
        if len(neutral) < 30:
            neutral = belt_pixels
        med_L = float(np.median(neutral[:, 0]))
        med_a = float(np.median(neutral[:, 1]))
        med_b = float(np.median(neutral[:, 2]))

        dL = np.abs(lab[:, :, 0] - med_L)
        dC = np.hypot(lab[:, :, 1] - med_a, lab[:, :, 2] - med_b)
        score = np.maximum(dC * 1.45, dL * 0.90)
        fg = ((score > 26.0) & (belt_mask > 0)).astype(np.uint8) * 255

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)

        dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
        max_dist = float(dist.max())
        detections: List[Detection] = []
        if max_dist < 5.0:
            return detections

        peak_win = max(15, int(round(42 * scale))) | 1
        dilated = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_win, peak_win)))
        peaks = ((dist == dilated) & (dist > max(7.0 * scale, max_dist * 0.28))).astype(np.uint8)
        n_markers, markers = cv2.connectedComponents(peaks)

        if n_markers > 1:
            fg_bgr = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
            ws_markers = markers.astype(np.int32)
            bg_sure = (cv2.dilate(fg, k_open) == 0)
            ws_markers[bg_sure] = n_markers
            cv2.watershed(fg_bgr, ws_markers)

            inv_scale = 1.0 / scale
            for m_id in range(1, n_markers):
                comp = (ws_markers == m_id) & (fg > 0)
                c_ys, c_xs = np.where(comp)
                if len(c_xs) == 0:
                    continue
                x1 = float(c_xs.min()) * inv_scale
                y1 = float(c_ys.min()) * inv_scale
                x2 = float(c_xs.max() + 1) * inv_scale
                y2 = float(c_ys.max() + 1) * inv_scale
                bw, bh = x2 - x1, y2 - y1
                area = bw * bh
                if area < self.config.min_box_area_px or bw < 28 or bh < 24:
                    continue
                if bw > w * 0.48:
                    continue
                if (area / float(w * h)) > self.config.max_box_area_ratio:
                    continue
                fill_ratio = float(len(c_xs) * inv_scale * inv_scale) / max(1.0, area)
                if fill_ratio < 0.30:
                    continue
                conf = min(0.88, 0.45 + 0.35 * fill_ratio)
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=conf,
                        class_id=99,
                        class_name="parcel",
                    )
                )
        return detections

    @staticmethod
    def _merge_hybrid(
        yolo_dets: List[Detection], fg_dets: List[Detection], iou_suppress: float = 0.35
    ) -> List[Detection]:
        """Keep YOLO detections and add non-overlapping belt-surface parcel detections."""
        merged = list(yolo_dets)
        for fd in fg_dets:
            fx1, fy1, fx2, fy2 = fd.bbox
            fa = max(1.0, (fx2 - fx1) * (fy2 - fy1))
            overlaps = False
            total_covered = 0.0
            for yd in yolo_dets:
                yx1, yy1, yx2, yy2 = yd.bbox
                ix1, iy1 = max(fx1, yx1), max(fy1, yy1)
                ix2, iy2 = min(fx2, yx2), min(fy2, yy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                ya = max(1.0, (yx2 - yx1) * (yy2 - yy1))
                iou = inter / (fa + ya - inter + 1e-6)
                cover = inter / min(fa, ya)
                total_covered += inter / fa
                if iou > iou_suppress or cover > 0.50 or total_covered > 0.45:
                    overlaps = True
                    break
            if not overlaps:
                merged.append(fd)
        return merged

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection according to configured backend ('yolo', 'belt_surface', or 'hybrid')."""
        if self.backend == "belt_surface":
            return self._detect_belt_surface(frame)

        yolo_dets = self._detect_yolo(frame)
        if self.backend == "hybrid":
            fg_dets = self._detect_belt_surface(frame)
            return self._merge_hybrid(yolo_dets, fg_dets)
        return yolo_dets

    def _detect_yolo(self, frame: np.ndarray) -> List[Detection]:
        """Run YOLO detection down to low_conf_threshold for ByteTrack two-stage matching."""
        assert self.model is not None
        h, w = frame.shape[:2]
        crop_box = self._compute_roi_crop(w, h)
        if crop_box is not None:
            cx1, cy1, cx2, cy2 = crop_box
            infer_img = frame[cy1:cy2, cx1:cx2]
            offset_x, offset_y = cx1, cy1
        else:
            infer_img = frame
            offset_x, offset_y = 0, 0

        min_conf = min(self.config.conf_threshold, self.config.low_conf_threshold)
        predict_kwargs = dict(
            source=infer_img,
            conf=min_conf,
            iou=self.config.iou_threshold,
            imgsz=self.config.imgsz,
            classes=self.config.classes,
            agnostic_nms=self.config.agnostic_nms,
            max_det=self.config.max_det,
            device=self.device,
            verbose=False,
        )
        if self.config.half and self.device != "cpu":
            predict_kwargs["half"] = True

        results = self.model.predict(**predict_kwargs)

        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        belt_poly = None
        if self.config.belt_filter_polygon_norm:
            belt_poly = np.array(
                [[x * w, y * h] for x, y in self.config.belt_filter_polygon_norm],
                dtype=np.float32,
            )

        frame_area = float(w * h)
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, cls_ids):
            x1 = float(box[0]) + offset_x
            y1 = float(box[1]) + offset_y
            x2 = float(box[2]) + offset_x
            y2 = float(box[3]) + offset_y
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area < self.config.min_box_area_px:
                continue
            if frame_area > 0 and (area / frame_area) > self.config.max_box_area_ratio:
                continue

            if belt_poly is not None:
                # Use lower-center contact point (85% down the bbox) to test belt occupancy
                contact_pt = ((x1 + x2) * 0.5, y1 + 0.85 * (y2 - y1))
                if cv2.pointPolygonTest(belt_poly, contact_pt, False) < 0:
                    continue

            name = str(self.class_names.get(cls_id, cls_id))
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=name,
                )
            )
        return detections
