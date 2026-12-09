"""Virtual counting line logic with direction check, hysteresis, and anti-duplication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import math

from config import CounterConfig
from tracker import TrackedObject


@dataclass
class CrossingEvent:
    """Emitted when a tracked object cleanly crosses the virtual line."""

    track_id: int
    class_name: str
    position: Tuple[float, float]
    frame_index: int


class LineCounter:
    """Counts unique tracked objects crossing a configured line segment in one direction."""

    def __init__(self, config: CounterConfig) -> None:
        self.config = config
        self.total_count: int = 0
        self.counted_ids: Set[int] = set()
        # Last committed side (-1 or +1) outside hysteresis band per track_id
        self._committed_side: Dict[int, int] = {}
        self.last_crossing_frame: int = -1000
        self.events: List[CrossingEvent] = []

    def reset(self) -> None:
        self.total_count = 0
        self.counted_ids.clear()
        self._committed_side.clear()
        self.last_crossing_frame = -1000
        self.events.clear()

    def get_line_pixels(
        self, frame_width: int, frame_height: int
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        p1 = (
            int(round(self.config.line_p1_norm[0] * frame_width)),
            int(round(self.config.line_p1_norm[1] * frame_height)),
        )
        p2 = (
            int(round(self.config.line_p2_norm[0] * frame_width)),
            int(round(self.config.line_p2_norm[1] * frame_height)),
        )
        return p1, p2

    @staticmethod
    def _signed_distance_and_projection(
        pt: Tuple[float, float],
        p1: Tuple[int, int],
        p2: Tuple[int, int],
    ) -> Tuple[float, float, float]:
        """Return (signed_perp_dist_px, proj_along_segment_px, segment_length_px)."""
        vx = float(p2[0] - p1[0])
        vy = float(p2[1] - p1[1])
        seg_len = math.hypot(vx, vy)
        if seg_len < 1e-6:
            return 0.0, 0.0, 0.0
        ux, uy = vx / seg_len, vy / seg_len
        dx = pt[0] - p1[0]
        dy = pt[1] - p1[1]
        # Cross product gives signed perpendicular distance
        signed_dist = ux * dy - uy * dx
        proj = ux * dx + uy * dy
        return signed_dist, proj, seg_len

    def _direction_matches(
        self,
        prev_side: int,
        curr_side: int,
        p1: Tuple[int, int],
        p2: Tuple[int, int],
    ) -> bool:
        """Check whether transition prev_side -> curr_side matches configured flow direction."""
        direction = (self.config.direction or "any").lower().strip()
        if direction == "any":
            return prev_side != curr_side

        # Normal vector for +1 side: (-uy, ux) in image coords where +x is right, +y is down
        vx = float(p2[0] - p1[0])
        vy = float(p2[1] - p1[1])
        seg_len = math.hypot(vx, vy)
        if seg_len < 1e-6:
            return False
        nx, ny = -vy / seg_len, vx / seg_len  # points toward signed_dist > 0

        # Transition from prev_side to curr_side moves in direction (curr_side - prev_side) * n
        sign = 1.0 if curr_side > prev_side else -1.0
        move_x, move_y = sign * nx, sign * ny

        if direction == "left_to_right":
            return move_x > 0.25
        if direction == "right_to_left":
            return move_x < -0.25
        if direction == "top_to_bottom":
            return move_y > 0.25
        if direction == "bottom_to_top":
            return move_y < -0.25
        return True

    def update(
        self,
        tracks: List[TrackedObject],
        frame_width: int,
        frame_height: int,
        frame_index: int,
    ) -> List[CrossingEvent]:
        """Update line states for active tracks and return newly triggered crossing events."""
        p1, p2 = self.get_line_pixels(frame_width, frame_height)
        new_events: List[CrossingEvent] = []
        active_ids = {t.track_id for t in tracks}

        for track in tracks:
            signed_dist, proj, seg_len = self._signed_distance_and_projection(
                track.center, p1, p2
            )
            margin = self.config.segment_margin_px
            on_segment = (-margin) <= proj <= (seg_len + margin)

            if abs(signed_dist) <= self.config.hysteresis_px:
                # Inside deadband: keep previous committed side
                continue

            curr_side = 1 if signed_dist > 0 else -1
            prev_side: Optional[int] = self._committed_side.get(track.track_id)

            if prev_side is None:
                self._committed_side[track.track_id] = curr_side
                continue

            if curr_side != prev_side:
                if (
                    on_segment
                    and track.track_id not in self.counted_ids
                    and self._direction_matches(prev_side, curr_side, p1, p2)
                ):
                    self.counted_ids.add(track.track_id)
                    self.total_count += 1
                    self.last_crossing_frame = frame_index
                    ev = CrossingEvent(
                        track_id=track.track_id,
                        class_name=track.class_name,
                        position=track.center,
                        frame_index=frame_index,
                    )
                    self.events.append(ev)
                    new_events.append(ev)
                self._committed_side[track.track_id] = curr_side

        # Prune tracks no longer active (keep counted_ids forever so re-appearances don't recount)
        stale = [tid for tid in self._committed_side if tid not in active_ids]
        for tid in stale:
            del self._committed_side[tid]

        return new_events
