# HandSynth

A real-time hand gesture → MIDI controller built with **MediaPipe** (hand landmarks) and **RtMidi** (MIDI output), on Linux.

## Architecture

```
┌──────────────────────────────────────┐
│  mp_hand_sidecar  (Bazel / MediaPipe) │
│  - owns webcam                        │
│  - runs HandLandmarker                │
│  - emits NDJSON to stdout             │
└────────────────┬─────────────────────┘
                 │  stdout pipe (NDJSON)
┌────────────────▼─────────────────────┐
│  cv_synth  (CMake / plain C++)        │
│  - LandmarkClient reads pipe          │
│  - HandTracker converts to HandData   │
│  - MidiSender → RtMidi → DAW         │
└──────────────────────────────────────┘
```

The two processes are decoupled: **MediaPipe lives entirely inside the Bazel world**. The CMake app only links OpenCV, RtMidi, and pthread — zero MediaPipe headers or `.so` files needed.

## MIDI Map

| Control | MIDI CC |
|---|---|
| Thumb curl | CC20 |
| Index curl | CC21 |
| Middle curl | CC22 |
| Ring curl | CC23 |
| Pinky curl | CC24 |
| Hand X position | CC74 (filter cutoff) |
| Hand Y position | CC71 (resonance) |
| Average openness | CC1 (LFO rate) |

## Dependencies

### Sidecar (Bazel)

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) — already cloned and built
- Bazel 6.x (via `.bazelversion`)
- `hand_landmarker.task` model file

### Main app (CMake)

```bash
sudo apt install libopencv-dev librtmidi-dev
```

## Build

### 1. Build the MediaPipe sidecar

```bash
# From inside your mediapipe clone:
cp -r /path/to/HandSynth/mp_sidecar ~/mediapipe/
cd ~/mediapipe

bazel build -c opt \
  --define MEDIAPIPE_DISABLE_GPU=1 \
  --action_env PYTHON_BIN_PATH=$(which python3) \
  //mp_sidecar:mp_hand_sidecar
```

### 2. Download the hand landmark model

```bash
mkdir -p models
wget -q https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task \
  -O models/hand_landmarker.task
```

### 3. Build cv_synth

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release .
cmake --build build -j$(nproc)
```

## Run

```bash
./build/cv_synth \
  ~/mediapipe/bazel-bin/mp_sidecar/mp_hand_sidecar \
  models/hand_landmarker.task
```

Or with default paths (if binary is next to the mediapipe repo):

```bash
./build/cv_synth
```

Press `q` or `Esc` to quit.

## Project layout

```
HandSynth/
├── mp_sidecar/                 ← Bazel target, built inside ~/mediapipe/
│   ├── BUILD
│   └── mp_hand_sidecar.cc      ← MediaPipe runner, emits NDJSON
├── include/
│   ├── LandmarkTypes.hpp       ← Shared data model (no MediaPipe deps)
│   ├── LandmarkClient.hpp      ← Pipe reader interface
│   ├── HandTracker.hpp         ← High-level hand API
│   └── MidiSender.hpp
├── src/
│   ├── main.cpp
│   ├── HandTracker.cpp
│   ├── LandmarkClient.cpp      ← Spawns sidecar, parses NDJSON
│   ├── MidiSender.cpp
│   └── GestureMapper.cpp
├── models/                     ← Put hand_landmarker.task here
└── CMakeLists.txt
```
