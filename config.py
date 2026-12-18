"""
Central configuration for the Missing Person Identification System.

Every path and threshold lives here, so no other file hard-codes a
location. Values can be overridden with environment variables, e.g.

    set MPAI_DATASET_DIR=D:\\datasets\\lfw_funneled      (Windows)
    export MPAI_DATASET_DIR=/data/lfw_funneled          (Linux/Mac)
"""

import os
from pathlib import Path

# Project root = folder that contains this file
ROOT_DIR = Path(__file__).resolve().parent


def _path(env_name: str, default: Path) -> Path:
    value = os.getenv(env_name)
    return Path(value).expanduser().resolve() if value else default


# ---------------------------------------------------------------- paths
DB_PATH = _path("MPAI_DB_PATH", ROOT_DIR / "database" / "missing_persons.db")
UPLOAD_DIR = _path("MPAI_UPLOAD_DIR", ROOT_DIR / "uploads")
GALLERY_DIR = _path("MPAI_GALLERY_DIR", ROOT_DIR / "uploads" / "gallery")
RESULTS_DIR = _path("MPAI_RESULTS_DIR", ROOT_DIR / "results")

# LFW dataset (only needed for bulk registration and evaluation)
DATASET_DIR = _path("MPAI_DATASET_DIR", Path(r"D:\dwonload\project\lfw_funneled"))

# ---------------------------------------------------------------- model
MODEL_NAME = os.getenv("MPAI_MODEL", "buffalo_l")  # InsightFace (RetinaFace + ArcFace R100)
CTX_ID = int(os.getenv("MPAI_CTX_ID", "-1"))       # -1 = CPU, 0 = first GPU
DET_SIZE = (640, 640)

# ---------------------------------------------------------------- matching
# Cosine similarity thresholds. MATCH_THRESHOLD should be replaced with the
# value printed by `python -m scripts.evaluate` (stored in results/metrics.json).
MATCH_THRESHOLD = float(os.getenv("MPAI_MATCH_THRESHOLD", "0.45"))
POSSIBLE_MATCH_THRESHOLD = float(os.getenv("MPAI_POSSIBLE_THRESHOLD", "0.35"))
TOP_K = 5

# ---------------------------------------------------------------- face quality
MIN_FACE_SIZE = 40        # pixels, smaller faces are unreliable
BLUR_THRESHOLD = 60.0     # variance of Laplacian below this = blurry
LOW_QUALITY_SCORE = 0.5   # overall quality (0-1) below this triggers a warning

# Backend URL used by the Streamlit frontend
BACKEND_URL = os.getenv("MPAI_BACKEND_URL", "http://127.0.0.1:8000")

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for _d in (DB_PATH.parent, UPLOAD_DIR, GALLERY_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
