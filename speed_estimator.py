"""Individual object speed estimation with calibration and temporal smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple

from calibration import SpatialCalibrator
from config import SpeedConfig
from tracker import TrackedObject


@dataclass
class ObjectSpeedInfo:
    """Computed speed telemetry for a single tracked object."""

    track_id: int
    speed: float  # m/s if calibrated, px/s otherwise
    unit: str  # "m/s" or "px/s"
    instant_speed: float
    is_stationary: bool


class ObjectSpeedEstimator:
    """Estimates per-object speeds using real elapsed frame timestamps and window smoothing."""

    def __init__(self, config: SpeedConfig, calibrator: SpatialCalibrator) -> None:
        self.config = config
        self.calibrator = calibrator
        # track_id -> deque of (timestamp_sec, cx_px, cy_px)
        self._history: Dict[int, Deque[Tuple[float, float, float]]] = {}
        self._smoothed_speed: Dict[int, float] = {}

    def reset(self) -> None:
        self._history.clear()
        self._smoothed_speed.clear()

    def update(
        self,
        tracks: List[TrackedObject],
        timestamp_sec: float,
    ) -> Dict[int, ObjectSpeedInfo]:
        """Update and return speed telemetry for every active tracked object."""
        results: Dict[int, ObjectSpeedInfo] = {}
        active_ids = {t.track_id for t in tracks}
        unit = self.calibrator.speed_unit
        max_spd = (
            self.config.max_speed_mps
            if self.calibrator.is_calibrated
            else self.config.max_speed_pxps
        )
        stat_thresh = (
            self.config.stationary_thresh_mps
            if self.calibrator.is_calibrated
            else self.config.stationary_thresh_pxps
        )

        for track in tracks:
            tid = track.track_id
            hist = self._history.setdefault(
                tid, deque(maxlen=max(2, self.config.window_frames + 1))
            )

            # Append observed positions; avoid injecting predicted positions twice
            if not track.is_predicted or len(hist) == 0:
                hist.append((timestamp_sec, track.center[0], track.center[1]))

            if len(hist) < 2:
                prev_ema = self._smoothed_speed.get(tid, 0.0)
                results[tid] = ObjectSpeedInfo(
                    track_id=tid,
                    speed=prev_ema,
                    unit=unit,
                    instant_speed=0.0,
                    is_stationary=prev_ema < stat_thresh,
                )
                continue

            ref_ts, ref_x, ref_y = hist[0]
            curr_ts, curr_x, curr_y = hist[-1]
            dt = curr_ts - ref_ts

            if dt < self.config.min_dt_sec:
                prev_ema = self._smoothed_speed.get(tid, 0.0)
                results[tid] = ObjectSpeedInfo(
                    track_id=tid,
                    speed=prev_ema,
                    unit=unit,
                    instant_speed=0.0,
                    is_stationary=prev_ema < stat_thresh,
                )
                continue

            disp = self.calibrator.displacement((ref_x, ref_y), (curr_x, curr_y))
            raw_speed = disp / dt
            if raw_speed > max_spd:
                raw_speed = self._smoothed_speed.get(tid, max_spd)

            if tid not in self._smoothed_speed:
                smoothed = raw_speed
            else:
                alpha = self.config.ema_alpha
                smoothed = alpha * raw_speed + (1.0 - alpha) * self._smoothed_speed[tid]

            if smoothed < stat_thresh:
                smoothed = 0.0

            self._smoothed_speed[tid] = smoothed
            results[tid] = ObjectSpeedInfo(
                track_id=tid,
                speed=smoothed,
                unit=unit,
                instant_speed=raw_speed,
                is_stationary=(smoothed == 0.0),
            )

        # Prune expired tracks
        stale = [tid for tid in self._history if tid not in active_ids]
        for tid in stale:
            self._history.pop(tid, None)
            self._smoothed_speed.pop(tid, None)

        return results
