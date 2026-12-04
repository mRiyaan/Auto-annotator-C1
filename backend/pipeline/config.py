"""Pipeline settings (override in backend/.env)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import config as base_config

# Frames, datasets, runs and exports per agent project. Point this at bulk /
# external storage: frames and calibration sets get large.
PIPELINE_DATA_DIR = Path(
    os.getenv("PIPELINE_DATA_DIR", str(base_config.STORAGE_DIR / "pipeline"))
).expanduser()

# Folders the pipeline may read raw video from (colon-separated).
VIDEO_ROOTS = [
    Path(p).expanduser().resolve()
    for p in os.getenv("PIPELINE_VIDEO_ROOTS", str(Path.home())).split(os.pathsep)
    if p.strip()
]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".ts", ".m4v", ".webm", ".h264", ".h265"}

# Base weights for a first training run (downloaded by Ultralytics on first use).
DEFAULT_BASE_MODEL = os.getenv("PIPELINE_BASE_MODEL", "yolov8s.pt")

# Deployed-config defaults (KNOWLEDGE.md §8: evaluate the way you deploy).
DEPLOY_CONF = float(os.getenv("PIPELINE_DEPLOY_CONF", "0.35"))
DEPLOY_IOU = float(os.getenv("PIPELINE_DEPLOY_IOU", "0.45"))
DEFAULT_IMGSZ = int(os.getenv("PIPELINE_IMGSZ", "640"))

# Leak / thinning thresholds (dHash Hamming distance, 64-bit hash).
THIN_DHASH_BITS = 10
LEAK_DHASH_BITS = 10

PYTHON = sys.executable
BACKEND_DIR = base_config.BACKEND_DIR

PIPELINE_DATA_DIR.mkdir(parents=True, exist_ok=True)
