import cv2
import time
import json
import os
import numpy as np
from pathlib import Path
from .detector import YOLODetector
from .tracker import DeepSortWrapper  
from .homography import HomographyCalibrator
from .utils import draw_annotations


def process_video(input_path):
    """
    Process a video file using YOLOv8 + DeepSORT tracking.
    Detects, tracks, computes real-world speed (km/h) and saves annotated video.
    """
    # -------------------- SETUP --------------------
    CALIB_FILE = Path(__file__).resolve().parent / 'calibration.json'
    if not CALIB_FILE.exists():
        raise FileNotFoundError(f"Calibration file not found: {CALIB_FILE}")

    with open(CALIB_FILE, 'r') as f:
        calib = json.load(f)

    # Load calibration & components
    hom = HomographyCalibrator(np.array(calib['image_points']),
                               np.array(calib['world_points']))
    detector = YOLODetector('yolov8n.pt', conf_thres=0.4)
    tracker = DeepSortWrapper(max_age=30, n_init=3, embedder="mobilenet")

    # Video setup
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video source: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(3)), int(cap.get(4))

    output_dir = Path("media/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"output_{int(time.time())}.mp4"

    out = cv2.VideoWriter(str(output_path),
                          cv2.VideoWriter_fourcc(*'mp4v'),
                          fps, (w, h))

    # -------------------- PROCESS --------------------
    frame_idx = 0
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        now = time.time()
        dt = now - prev_time
        prev_time = now

        # YOLO detection
        detections = detector.detect(frame)  # list of [x1,y1,x2,y2,score,label]
        if not detections:
            out.write(frame)
            continue

        # DeepSORT tracking (pass frame for embeddings)
        tracks = tracker.update(detections, frame=frame)

        annotations = []
        for tr in tracks:
            x1, y1, x2, y2, tid = map(int, tr)
            cx, cy = (x1 + x2) // 2, y2  # bottom center (on road)
            world_pt = hom.image_to_world((cx, cy))

            # Update track’s world position and compute speed
            tracker.add_world_position(tid, frame_idx, world_pt)
            speed = tracker.get_speed_kmph(tid, dt)
            direction = tracker.get_direction(tid)

            # Match label from detection (simple overlap)
            label = 'vehicle'
            for det in detections:
                dx1, dy1, dx2, dy2, score, det_label = det[:6]
                if cx >= dx1 and cx <= dx2 and cy >= dy1 and cy <= dy2:
                    label = det_label
                    break

            annotations.append({
                'box': (x1, y1, x2, y2),
                'id': tid,
                'label': label,
                'speed': speed,
                'direction': direction
            })

        out_frame = draw_annotations(frame, annotations)
        out.write(out_frame)

    # -------------------- CLEANUP --------------------
    cap.release()
    out.release()
    print(f"[INFO] Processed video saved to: {output_path}")
    return str(output_path)
