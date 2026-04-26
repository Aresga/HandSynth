# cv-synth (C++ ONNX Runtime + YOLO Hand Tracking + MIDI)

This project uses YOLO-based hand tracking with ONNX Runtime to detect hand landmarks and maps hand gestures to MIDI controls for real-time synthesizer control.

## Features

- Real-time hand detection and landmark tracking using YOLO models
- Gesture-to-MIDI mapping for synthesizer control
- ONNX Runtime backend with CPU and CUDA support
- Virtual MIDI output for integration with DAWs and synths
- OpenCV for camera input and visualization

## C++ Dependencies

- OpenCV
- RtMidi
- ONNX Runtime (CPU or GPU version)

## Installing ONNX Runtime

Download the appropriate ONNX Runtime release from [GitHub](https://github.com/microsoft/onnxruntime/releases).

### CPU-only version:
```bash
ORT_VER=1.20.1
wget https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz
sudo tar -xzf onnxruntime-linux-x64-${ORT_VER}.tgz -C /opt
sudo ln -s /opt/onnxruntime-linux-x64-${ORT_VER} /opt/onnxruntime
```

### GPU (CUDA) version:
```bash
ORT_VER=1.20.1
wget https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-gpu-${ORT_VER}.tgz
sudo tar -xzf onnxruntime-linux-x64-gpu-${ORT_VER}.tgz -C /opt
sudo ln -s /opt/onnxruntime-linux-x64-gpu-${ORT_VER} /opt/onnxruntime-gpu
```

## Build

### CPU build:
```bash
cmake -S . -B build -DORT_ROOT=/opt/onnxruntime
cmake --build build -j
```

### GPU build:
```bash
cmake -S . -B build -DORT_ROOT=/opt/onnxruntime-gpu -DWITH_CUDA=ON
cmake --build build -j
```

## Models

Place YOLO hand detection models in the `models/` directory. The project includes several model files:
- `hand_keypoints.onnx` - Main hand keypoints model
- `hand_tracker_v2.onnx` - Alternative tracker model
- `hand_tracker.onnx` - Legacy tracker model
- `yolov8n-pose.onnx` - Pose estimation model

## Run

### CPU mode (default):
```bash
./build/cv_synth
```

### GPU mode:
```bash
CV_SYNTH_USE_CUDA=1 ./build/cv_synth
```

You can specify a custom model path:
```bash
./build/cv_synth models/hand_tracker_v2.onnx
```

## Controls

- `q` - Quit the application
- `m` - Toggle mirror preview
- `d` - Toggle debug skeleton overlay

## MIDI Mapping

The system maps hand gestures to synthesizer parameters via MIDI CC messages:

- **Pinch distance** (thumb ↔ index fingertips): CC74 (cutoff)
- **Hand openness** (avg fingertip distance from wrist): CC76 (LFO rate)
- **Finger count** (0-5 extended fingers): CC71 (resonance)
- **Wrist Y position** (vertical hand position, inverted): CC91 (reverb)
- **Hand tilt** (wrist → middle MCP angle): CC73 (attack)
- **Hand envelope** (ring fingertip ↔ middle fingertip): CC64 (alienT)

Virtual MIDI output port: `cv-synth-yolo`

## Integration with DAW/Synth

1. Route the virtual MIDI output (`cv-synth-yolo`) into your DAW or synthesizer
2. For remote machines, use network MIDI (RTP-MIDI/JACK bridge)
3. Map the CC parameters to your synth controls

## Project Structure

- `src/` - Source code (HandTracker, GestureMapper, MidiSender, main)
- `include/` - Header files
- `models/` - YOLO model files (.onnx)
- `py/` - Python utilities for model export/conversion
- `tools/` - Model conversion scripts
- `scripts/` - Setup scripts

## Notes

- Currently detects only the highest-confidence hand in frame
- Uses exponential smoothing to reduce gesture jitter
- Supports 1280x720 camera input (configurable)
- CUDA acceleration available if ONNX Runtime GPU version is installed
