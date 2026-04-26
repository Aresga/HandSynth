# Models

## 1. Install ONNX Runtime (C++ SDK) — one time

```bash
ORT_VER=1.20.1
wget https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz
sudo tar -xzf onnxruntime-linux-x64-${ORT_VER}.tgz -C /opt
# Optionally rename for convenience:
sudo ln -s /opt/onnxruntime-linux-x64-${ORT_VER} /opt/onnxruntime
```

## 2. Train your hand-keypoint model (Python, once)

```bash
pip install ultralytics

# Fine-tune from nano pose checkpoint (~100 epochs, ~10 min on GPU)
yolo pose train \
  data=hand-keypoints.yaml \
  model=yolo11n-pose.pt \
  epochs=100 imgsz=640 \
  name=hand_kp_nano
```

Dataset: https://docs.ultralytics.com/datasets/pose/hand-keypoints/

## 3. Export PT -> ONNX (Python, once)

```bash
python3 tools/export_to_onnx.py \
  --model runs/pose/hand_kp_nano/weights/best.pt
# -> models/hand_keypoints.onnx
```

## 4. Build & run (pure C++, no Python)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DORT_ROOT=/opt/onnxruntime .
cmake --build build -j$(nproc)

./build/cv_synth models/hand_keypoints.onnx
```

## Using the general body-pose model as a temporary stand-in

Export `yolo11n-pose.pt` (17 keypoints, COCO body) the same way:

```bash
python3 tools/export_to_onnx.py --model yolo11n-pose.pt --out models/body_pose.onnx
./build/cv_synth models/body_pose.onnx
```

Finger curl won't work (only 17 kpts), but wrist position and MIDI CC74/CC71
will respond to hand movement immediately.
