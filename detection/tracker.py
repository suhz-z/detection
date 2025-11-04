# deep_sort_wrapper.py
"""
Wrapper for deep-sort-realtime so main.py can call tracker.update(detections)
and get back tracks like [[x1,y1,x2,y2,track_id], ...]
Also exposes helper to add world positions and get speed/direction if needed.
"""

from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
from collections import OrderedDict
import math

class DeepSortWrapper:
    def __init__(self, max_age=30, max_iou_distance=0.7, n_init=3, embedder="mobilenet", **kwargs):
        # create DeepSort tracker
        # embedder can be 'mobilenet' (default) or 'torchreid' if available
        self.tracker = DeepSort(max_age=max_age, n_init=n_init, max_iou_distance=max_iou_distance, embedder=embedder)
        # store per-track world history for speed calc similar to your old Track
        self.world_history = {}  # track_id -> list of (frame_idx, (x_m, y_m))

    def update(self, detections, frame=None):
        """
        detections: N x [x1,y1,x2,y2,score,label]  (label optional)
        frame: the BGR image (required by some embedder backends for cropping)
        Returns: list of tracks as [[x1,y1,x2,y2,track_id], ...]
        """
        # deep-sort-realtime expects detections formatted as:
        # each detection -> (tlwh, confidence, class_name)
        formatted = []
        for d in detections:
            x1,y1,x2,y2,score,label = d[:6]
            w = x2 - x1
            h = y2 - y1
            tlwh = [int(x1), int(y1), int(w), int(h)]
            formatted.append((tlwh, float(score), label))

        # update returns list of Track objects with .bbox, .track_id, .det_conf
        tracks = self.tracker.update_tracks(formatted, frame=frame)

        out = []
        for tr in tracks:
            if not tr.is_confirmed():
                continue
            tlwh = tr.to_tlwh()    # [x, y, w, h]
            x1, y1, w, h = map(int, tlwh)
            x2 = x1 + w
            y2 = y1 + h
            tid = int(tr.track_id)
            out.append([x1, y1, x2, y2, tid])
        return out

    # --- helper methods for world history / speed estimation ---------------------------------
    def add_world_position(self, track_id, frame_idx, world_pt):
        lst = self.world_history.setdefault(track_id, [])
        lst.append((frame_idx, tuple(world_pt)))
        if len(lst) > 30:
            lst.pop(0)

    def get_speed_kmph(self, track_id, dt):
        lst = self.world_history.get(track_id, [])
        if len(lst) < 2 or dt <= 0:
            return 0.0
        (_, p1), (_, p2) = (lst[-2], lst[-1])
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist_m = math.hypot(dx, dy)
        speed_ms = dist_m / dt
        return speed_ms * 3.6

    def get_direction(self, track_id):
        lst = self.world_history.get(track_id, [])
        if len(lst) < 2:
            return None
        (_, p1), (_, p2) = (lst[-2], lst[-1])
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        angle = math.degrees(math.atan2(dy, dx))
        if abs(angle) < 45:
            return 'right'
        if abs(angle) > 135:
            return 'left'
        if angle > 0:
            return 'down'
        return 'up'
