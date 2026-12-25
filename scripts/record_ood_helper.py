"""Record my own test clips from the webcam, auto-trim to the spoken word, and file by class.

  uv run python -m scripts.record_ood_helper --per_class 5
Keys:  SPACE = record   n = skip class   d = delete last clip   q = quit
Clips land in data/raw_ood/<class>/NNN.mp4 (same trim margin as the GRID training clips)."""
import argparse
import time

import cv2
import numpy as np

import config
from src import preprocess

MARGIN = 3  # frames kept around the word (matches prepare_grid --context)


def mouth_motion(frames):
    """Per-frame motion energy inside the mouth crop. None entries -> no face."""
    prev, out = None, []
    for f in frames:
        lm = preprocess.detect_landmarks(f)
        if lm is None:
            out.append(0.0); prev = None; continue
        g = cv2.cvtColor(preprocess.level_and_crop(f, lm), cv2.COLOR_BGR2GRAY).astype(np.float32)
        out.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    return np.array(out)


def trim(frames, frac=0.3):
    """Keep frames from first to last strong mouth movement, plus a small margin."""
    m = mouth_motion(frames)
    if m.max() <= 0:
        return frames
    active = np.where(m > frac * m.max())[0]
    return frames[max(0, active[0] - MARGIN): active[-1] + 1 + MARGIN]


def save_video(frames, path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no_trim", action="store_true")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("cannot open the webcam (check camera permission for your terminal)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    last = None
    for cls in config.CLASSES:
        d = config.RAW_OOD / cls
        d.mkdir(parents=True, exist_ok=True)
        have = len(list(d.glob("*.mp4")))
        while have < args.per_class:
            ok, frame = cap.read()
            if not ok:
                break
            view = frame.copy()
            cv2.putText(view, f'say "{cls.upper()}"  ({have}/{args.per_class})  SPACE=record',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("record", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                cap.release(); cv2.destroyAllWindows(); return
            if k == ord("n"):
                break
            if k == ord("d") and last is not None and last.exists():
                last.unlink(); have -= 1; last = None
            if k == ord(" "):
                for c in (3, 2, 1):
                    ok, f = cap.read()
                    cv2.putText(f, str(c), (280, 260), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 6)
                    cv2.imshow("record", f); cv2.waitKey(1000)
                frames, t0 = [], time.time()
                while time.time() - t0 < args.seconds:
                    ok, f = cap.read()
                    if ok:
                        frames.append(f)
                        cv2.imshow("record", f); cv2.waitKey(1)
                kept = frames if args.no_trim else trim(frames)
                last = d / f"{have + 1:03d}.mp4"
                save_video(kept, last, fps)
                print(f"{cls}: saved {last.name} ({len(kept)}/{len(frames)} frames)")
                have += 1
    cap.release(); cv2.destroyAllWindows()
    print("done. next: uv run python -m src.prepare_ood --debug_vis")


if __name__ == "__main__":
    main()
