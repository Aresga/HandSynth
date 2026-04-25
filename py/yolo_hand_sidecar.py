#!/usr/bin/env python3
"""YOLO-pose hand-tracking sidecar.

Streams one NDJSON line per frame to stdout:
  {"frame_id": N, "hands": [{"label": "Hand", "landmarks": [{"x":0.5,"y":0.3,"z":0.0}, ...]}, ...]}

Usage:
  python3 yolo_hand_sidecar.py [model.pt] [camera_idx] [num_hands]

Default model: models/yolo11n-pose.pt  (auto-downloaded by ultralytics on first run)
If you trained a custom hand-keypoint model, pass its path as argv[1].

Dependencies:
  pip install ultralytics opencv-python
"""

import sys
import json
import cv2
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
MODEL_PATH  = sys.argv[1] if len(sys.argv) > 1 else "models/yolo11n-pose.pt"
CAMERA_IDX  = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NUM_HANDS   = int(sys.argv[3]) if len(sys.argv) > 3 else 2
CONF        = 0.25

print(f"[sidecar] model={MODEL_PATH} camera={CAMERA_IDX} num_hands={NUM_HANDS}", file=sys.stderr, flush=True)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
model = YOLO(MODEL_PATH)
print(f"[sidecar] YOLO model loaded", file=sys.stderr, flush=True)

# ---------------------------------------------------------------------------
# Open camera
# ---------------------------------------------------------------------------
cap = cv2.VideoCapture(CAMERA_IDX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print(f"[sidecar] Cannot open camera {CAMERA_IDX}", file=sys.stderr, flush=True)
    sys.exit(1)

print("[sidecar] Camera open", file=sys.stderr, flush=True)

# ---------------------------------------------------------------------------
# Inference loop — emit NDJSON on stdout
# ---------------------------------------------------------------------------
frame_id = 0

while True:
    ok, frame = cap.read()
    if not ok or frame is None:
        continue

    results = model(frame, conf=CONF, verbose=False)

    hands = []
    for r in results:
        if r.keypoints is None:
            continue
        kpts = r.keypoints.xyn  # shape (N_detections, K_keypoints, 2), normalized 0..1
        for i, person_kpts in enumerate(kpts):
            if i >= NUM_HANDS:
                break
            landmarks = [
                {"x": float(pt[0]), "y": float(pt[1]), "z": 0.0}
                for pt in person_kpts
            ]
            hands.append({"label": "Hand", "landmarks": landmarks})

    line = json.dumps({"frame_id": frame_id, "hands": hands})
    print(line, flush=True)  # stdout -> C++ popen pipe
    frame_id += 1
