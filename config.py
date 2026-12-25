"""Central settings for the lip-reader project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_PUBLIC = DATA_DIR / "raw_public"
RAW_OOD = DATA_DIR / "raw_ood"
PROCESSED = DATA_DIR / "processed"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "outputs"

# Clip shape
T = 30
H = 64
W = 128

# Classes (GRID digits)
CLASSES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
NUM_CLASSES = len(CLASSES)

# Mouth crop: crop width as a multiple of the mouth-corner distance
MOUTH_WIDTH_SCALE = 1.8
FACE_MISS_MAX_FRAC = 0.5  # reject clip if more than this share of frames has no face

# Training
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-2
EPOCHS = 40
PATIENCE = 8
NUM_VAL_SPEAKERS = 3
SEED = 0

# Model
GRU_HIDDEN = 128
GRU_LAYERS = 1
GRU_DROPOUT = 0.3
HEAD_DROPOUT = 0.4
MAX_PARAMS = 2_000_000

# Augmentation
FLIP_P = 0.5
FRAME_DROP_P = 0.3
BRIGHTNESS = 0.2
CONTRAST = 0.2
