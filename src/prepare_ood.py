"""Preprocess my own clips: data/raw_ood/<class>/*.mp4 -> data/processed/ood/<class>/*.pt
Uses the exact same pipeline (src/preprocess.py) as the public data."""
import argparse
from pathlib import Path

import torch

import config
from src import preprocess

EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug_vis", action="store_true", help="save mouth-crop videos to compare framing")
    args = ap.parse_args()
    n = bad = 0
    for cls in config.CLASSES:
        for v in sorted((config.RAW_OOD / cls).glob("*")):
            if v.suffix.lower() not in EXTS:
                continue
            res = preprocess.process_video(v, return_crops=args.debug_vis)
            if res is None:
                print("no face found:", v)
                bad += 1
                continue
            t, crops = res if args.debug_vis else (res, None)
            out = config.PROCESSED / "ood" / cls / (v.stem + ".pt")
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(t, out)
            if args.debug_vis:
                preprocess.save_debug(crops, config.OUT_DIR / "debug" / "ood" / f"{cls}_{v.stem}.mp4")
            n += 1
    print(f"processed {n} clips, {bad} failed")


if __name__ == "__main__":
    main()
