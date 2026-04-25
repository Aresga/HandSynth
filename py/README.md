# cv-synth (MediaPipe MIDI)

This project now includes a MediaPipe-based hand tracking path that maps all five fingers to MIDI controls.

## Why MediaPipe

MediaPipe Hands provides 21 hand landmarks, so you can map individual finger motion instead of just wrist points.

## Quick start

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run:

```bash
python3 mediapipe_midi.py
```

## MIDI mapping

- Finger curl (thumb -> pinky): `CC20`, `CC21`, `CC22`, `CC23`, `CC24`
- Hand X position: `CC74` (common cutoff mapping)
- Hand Y position: `CC71` (resonance-style control)
- Average openness: `CC1` (mod wheel / expression)
- Pinch (thumb-index): Note `C4` (`MIDI note 60`) gate on/off

## Output options

- Default: creates a virtual MIDI output port `cv-synth-mediapipe`.
- Existing port: use `--port-index <index>`.
- List ports:

```bash
python3 mediapipe_midi.py --list-ports
```

## GarageBand / external synth routing

- Local machine: connect the virtual port to a MIDI bridge recognized by your DAW.
- Another machine: use a network MIDI bridge (for example RTP-MIDI) and open that output port with `--port-index`.

## Notes

- The original C++ YOLO path remains in the repo for reference.
- Press `q` or `Esc` to quit.
