#!/usr/bin/env python3
"""Offline PT -> ONNX export. Run once, then never need Python again.

Usage:
  python3 tools/export_to_onnx.py --model runs/pose/hand_kp_nano/weights/best.pt

Output: models/hand_keypoints.onnx
"""
import argparse, shutil
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to .pt file")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out",   default="models/hand_keypoints.onnx")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    exported = model.export(format="onnx", imgsz=args.imgsz, simplify=True)
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(exported, dst)
    print(f"\nExported -> {dst}")
    print("Now build and run:")
    print(f"  cmake -B build -DORT_ROOT=/opt/onnxruntime .")
    print(f"  cmake --build build -j$(nproc)")
    print(f"  ./build/cv_synth {dst}")

if __name__ == "__main__":
    main()
