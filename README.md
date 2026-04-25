# cv-synth (C++ MediaPipe + MIDI)

This project tracks a hand with MediaPipe (21 landmarks) and maps finger motion to MIDI controls.

## C++ dependencies

- OpenCV
- RtMidi
- MediaPipe Tasks C++ SDK (headers + shared libraries)

Set `MEDIAPIPE_TASKS_ROOT` to your SDK install root (defaults to `/opt/mediapipe`).

Expected files:

- `${MEDIAPIPE_TASKS_ROOT}/include/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h`
- `${MEDIAPIPE_TASKS_ROOT}/lib/libmediapipe_tasks_vision.so`
- `${MEDIAPIPE_TASKS_ROOT}/lib/libmediapipe_framework.so`

## Build

```bash
cmake -S . -B build -DMEDIAPIPE_TASKS_ROOT=/opt/mediapipe
cmake --build build -j
```

## Run

Put the MediaPipe hand model at `models/hand_landmarker.task`, then run:

```bash
./build/cv_synth
```

## MIDI mapping

- Finger curl (thumb -> pinky): `CC20`, `CC21`, `CC22`, `CC23`, `CC24`
- Hand X position: `CC74` (cutoff style)
- Hand Y position: `CC71` (resonance style)
- Hand openness: `CC76` (LFO rate style)

Virtual MIDI output port: `cv-synth-mediapipe`

## External synth / GarageBand

- Route the virtual MIDI output into your DAW or synth host.
- For another machine, bridge with network MIDI (RTP-MIDI/JACK bridge) and select that endpoint in your DAW.
