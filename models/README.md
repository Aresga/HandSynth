# Models

## YOLO Pose — quick start (pretrained general pose)

The sidecar defaults to `yolo11n-pose.pt`. Ultralytics **auto-downloads** it
on first run if it is not already here:

```bash
python3 -c "from ultralytics import YOLO; YOLO('yolo11n-pose.pt')"
# or just run the sidecar and it will fetch it automatically
```

The general pose model detects 17 body keypoints (COCO). It will work for
basic wrist/finger proxies but is not tuned for fine-grained hand landmarks.

## YOLO Hand-Keypoints (recommended)

Train a dedicated 21-keypoint hand model using the Ultralytics hand-keypoints
dataset. This gives you the same MediaPipe-style 21 landmark topology.

```bash
pip install ultralytics

# Fine-tune from a nano pose checkpoint (~1 min on GPU)
yolo pose train \
  data=hand-keypoints.yaml \
  model=yolo11n-pose.pt \
  epochs=100 imgsz=640 \
  name=hand_kp_nano

# The trained weights will be at:
#   runs/pose/hand_kp_nano/weights/best.pt

# Use them:
./build/cv_synth py/yolo_hand_sidecar.py runs/pose/hand_kp_nano/weights/best.pt
```

Dataset reference: https://docs.ultralytics.com/datasets/pose/hand-keypoints/

## Pretrained hand-keypoint model (community)

If you don't want to train, check the Ultralytics HUB or Roboflow Universe
for pre-trained YOLO-pose hand-landmark models exported as `.pt`.
