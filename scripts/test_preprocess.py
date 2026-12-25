"""Standalone check for src/preprocess.py.
Usage: uv run python -m scripts.test_preprocess path/to/face_image_or_video
Builds a short clip from a face image (small shifts, one frame blanked to test the fallback)
and checks the output shape, dtype and normalisation."""
import sys
import cv2
import numpy as np
import config
from src import preprocess

src = sys.argv[1]
img = cv2.imread(src)
if img is not None:
    frames = []
    for i in range(20):
        M = np.float32([[1, 0, i % 4], [0, 1, i % 3]])
        frames.append(cv2.warpAffine(img, M, (img.shape[1], img.shape[0])))
    frames[7] = np.zeros_like(frames[7])  # no face in this frame -> must be interpolated
else:
    frames = preprocess.read_frames(src)

res = preprocess.process_frames(frames, return_crops=True)
assert res is not None, "face not detected"
t, crops = res
assert tuple(t.shape) == (1, config.T, config.H, config.W), t.shape
assert str(t.dtype) == "torch.float32"
assert abs(t.mean().item()) < 1e-3 and abs(t.std().item() - 1) < 1e-2
preprocess.save_debug(crops, config.OUT_DIR / "debug" / "selftest_mouth.mp4")
cv2.imwrite(str(config.OUT_DIR / "debug" / "selftest_frame.png"), crops[0])
print("OK", tuple(t.shape), t.dtype)
