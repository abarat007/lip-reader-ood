"""Turn a video (or a folder of frames) into a (1, 30, 64, 128) mouth-crop tensor.

The same code path is used for the public dataset and for my own webcam clips.
"""
import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

import config

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = config.ROOT / "models" / "face_landmarker.task"

# Face Mesh landmark ids
L_EYE_OUTER, R_EYE_OUTER = 263, 33   # eye corners (person's left / right)
MOUTH_L, MOUTH_R = 291, 61           # mouth corners
LIP_TOP, LIP_BOTTOM = 13, 14         # inner lips

_landmarker = None


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODEL_PATH.exists():
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1)
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


# ---------- reading frames ----------
def read_frames(path):
    """Return a list of BGR frames from a video file or a folder of images."""
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        frames = [cv2.imread(str(f)) for f in files]
        return [f for f in frames if f is not None]
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


# ---------- landmarks ----------
def detect_landmarks(frame_bgr):
    """Return an (N, 2) pixel array of face landmarks, or None if no face found."""
    import mediapipe as mp
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None
    h, w = frame_bgr.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)


def fill_missing(items):
    """Replace None entries by linear interpolation between neighbours (edge: copy nearest)."""
    idx = [i for i, x in enumerate(items) if x is not None]
    if not idx:
        return None
    out = list(items)
    for i in range(len(items)):
        if out[i] is not None:
            continue
        left = max((j for j in idx if j < i), default=None)
        right = min((j for j in idx if j > i), default=None)
        if left is None:
            out[i] = items[right]
        elif right is None:
            out[i] = items[left]
        else:
            a = (i - left) / (right - left)
            out[i] = (1 - a) * items[left] + a * items[right]
    return out


# ---------- geometry ----------
def level_and_crop(frame_bgr, lm):
    """Rotate so the eyes are level, then crop the mouth ROI and resize to (H, W)."""
    le, re = lm[L_EYE_OUTER], lm[R_EYE_OUTER]
    angle = np.degrees(np.arctan2(le[1] - re[1], le[0] - re[0]))  # tilt of the eye line
    mouth_c = (lm[MOUTH_L] + lm[MOUTH_R] + lm[LIP_TOP] + lm[LIP_BOTTOM]) / 4
    M = cv2.getRotationMatrix2D((float(mouth_c[0]), float(mouth_c[1])), float(angle), 1.0)
    h, w = frame_bgr.shape[:2]
    rotated = cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    # mouth corners after rotation
    pts = np.stack([lm[MOUTH_L], lm[MOUTH_R]]) @ M[:, :2].T + M[:, 2]
    mouth_w = float(np.linalg.norm(pts[0] - pts[1]))
    crop_w = max(mouth_w * config.MOUTH_WIDTH_SCALE * 1.5, 8.0)  # scale by mouth width
    crop_h = crop_w * config.H / config.W
    cx, cy = float(mouth_c[0]), float(mouth_c[1])  # rotation centre stays fixed
    x0, y0 = int(round(cx - crop_w / 2)), int(round(cy - crop_h / 2))
    x1, y1 = int(round(cx + crop_w / 2)), int(round(cy + crop_h / 2))
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        rotated = cv2.copyMakeBorder(rotated, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, x1, y0, y1 = x0 + pad, x1 + pad, y0 + pad, y1 + pad
    crop = rotated[y0:y1, x0:x1]
    return cv2.resize(crop, (config.W, config.H), interpolation=cv2.INTER_AREA)


# ---------- temporal ----------
def resample_to_T(frames, T=config.T):
    """Uniformly sample long clips; edge-pad short ones, to exactly T frames."""
    n = len(frames)
    if n >= T:
        idx = np.linspace(0, n - 1, T).round().astype(int)
        return [frames[i] for i in idx]
    return list(frames) + [frames[-1]] * (T - n)


def to_tensor(crops_gray):
    """List of (H, W) uint8 frames -> per-clip normalised (1, T, H, W) float32."""
    clip = np.stack(crops_gray).astype(np.float32)
    clip = (clip - clip.mean()) / (clip.std() + 1e-6)
    return torch.from_numpy(clip).unsqueeze(0)


# ---------- main entry ----------
def process_frames(frames, return_crops=False):
    """BGR frames -> (1, T, H, W) tensor. Returns None if too few frames have a face."""
    if len(frames) == 0:
        return None
    frames = resample_to_T(frames)
    lms = [detect_landmarks(f) for f in frames]
    missing = sum(l is None for l in lms) / len(lms)
    if missing > config.FACE_MISS_MAX_FRAC:
        return None
    lms = fill_missing(lms)
    crops = [level_and_crop(f, l) for f, l in zip(frames, lms)]
    gray = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in crops]
    tensor = to_tensor(gray)
    return (tensor, crops) if return_crops else tensor


def process_video(path, return_crops=False):
    return process_frames(read_frames(path), return_crops=return_crops)


def save_debug(crops, out_path, fps=10):
    """Write the mouth crops as an .mp4 (scaled up 3x) to eyeball the framing."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = config.H * 3, config.W * 3
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for c in crops:
        vw.write(cv2.resize(c, (w, h), interpolation=cv2.INTER_NEAREST))
    vw.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="video file or folder of frames")
    ap.add_argument("--out", default=None, help="output .pt path")
    ap.add_argument("--debug_vis", action="store_true", help="also save a mouth-crop .mp4")
    args = ap.parse_args()

    res = process_video(args.input, return_crops=args.debug_vis)
    if res is None:
        raise SystemExit("no usable face found in this clip")
    tensor, crops = res if args.debug_vis else (res, None)
    out = Path(args.out) if args.out else config.PROCESSED / (Path(args.input).stem + ".pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, out)
    print(f"saved {out} shape={tuple(tensor.shape)} dtype={tensor.dtype}")
    if args.debug_vis:
        dbg = config.OUT_DIR / "debug" / (Path(args.input).stem + "_mouth.mp4")
        save_debug(crops, dbg)
        print(f"debug video: {dbg}")


if __name__ == "__main__":
    main()
