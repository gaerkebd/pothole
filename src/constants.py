"""Project-wide constants: class mapping, paths, colors."""

from pathlib import Path

# ── Project root (two levels up from src/) ──────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Data paths ──────────────────────────────────────────────────────────
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
IMAGES_DIR = DATA_PROCESSED / "images"
LABELS_DIR = DATA_PROCESSED / "labels"

# ── Class mapping (RDD2022 4-class taxonomy) ────────────────────────────
CLASS_MAP = {
    "D00": 0,  # Longitudinal crack
    "D10": 1,  # Transverse crack
    "D20": 2,  # Alligator crack
    "D40": 3,  # Pothole
}

CLASS_NAMES = [
    "D00_longitudinal_crack",
    "D10_transverse_crack",
    "D20_alligator_crack",
    "D40_pothole",
]

NUM_CLASSES = len(CLASS_NAMES)

# ── Countries and their expected directory names ────────────────────────
TRAIN_COUNTRIES = ["Japan", "India", "Czech", "Norway", "China_MotorBike"]
HOLDOUT_COUNTRY = "United_States"
EXCLUDED = ["China_Drone"]  # overhead view, incompatible with dashcam

# ── Visualization colors (BGR for OpenCV) ───────────────────────────────
CLASS_COLORS = {
    0: (0, 0, 255),    # Red    — D00
    1: (0, 255, 0),    # Green  — D10
    2: (255, 0, 0),    # Blue   — D20
    3: (0, 165, 255),  # Orange — D40
}

# ── Training defaults ───────────────────────────────────────────────────
DEFAULT_IMG_SIZE = 640
DEFAULT_SEED = 42
