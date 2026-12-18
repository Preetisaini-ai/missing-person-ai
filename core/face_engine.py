"""
Face detection, embedding extraction and face-quality assessment.

Pipeline for one image:
    image -> RetinaFace detector -> 5-point alignment -> ArcFace (512-d)
          -> L2-normalised embedding + quality report

The InsightFace model is loaded only once per process (lazy singleton),
instead of at import time in every script as in the first prototype.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional

import cv2
import numpy as np

import config


@dataclass
class FaceQuality:
    """Simple, explainable quality signals for a detected face."""
    det_score: float          # detector confidence (0-1)
    face_size: int            # shorter side of the face box in pixels
    blur: float               # variance of Laplacian (higher = sharper)
    yaw: Optional[float]      # head rotation left/right in degrees, if available
    score: float              # combined quality in [0, 1]
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "det_score": round(self.det_score, 3),
            "face_size": self.face_size,
            "blur": round(self.blur, 1),
            "yaw": None if self.yaw is None else round(self.yaw, 1),
            "score": round(self.score, 3),
            "warnings": self.warnings,
        }


@dataclass
class FaceResult:
    embedding: np.ndarray     # shape (512,), L2-normalised, float32
    bbox: List[int]           # x1, y1, x2, y2
    quality: FaceQuality
    num_faces: int            # how many faces were found in the image


class FaceEngineError(Exception):
    """Raised for user-facing problems (unreadable image, no face...)."""


@lru_cache(maxsize=1)
def get_model():
    """Load InsightFace once and reuse it."""
    from insightface.app import FaceAnalysis  # imported lazily: heavy

    model = FaceAnalysis(name=config.MODEL_NAME)
    model.prepare(ctx_id=config.CTX_ID, det_size=config.DET_SIZE)
    return model


def read_image(source) -> np.ndarray:
    """Read an image from a path or from raw bytes (e.g. an upload)."""
    if isinstance(source, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
    else:
        # np.fromfile + imdecode handles non-ASCII Windows paths, cv2.imread does not
        img = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FaceEngineError("Image could not be read")
    return img


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norm, 1e-12, None)


def assess_quality(img: np.ndarray, face) -> FaceQuality:
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    h, w = img.shape[:2]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w), min(y2, h)
    face_size = max(0, min(x2 - x1, y2 - y1))

    crop = img[y1:y2, x1:x2]
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (112, 112))  # same scale for every face
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    else:
        blur = 0.0

    pose = getattr(face, "pose", None)  # (pitch, yaw, roll) with buffalo_l
    yaw = float(pose[1]) if pose is not None else None
    det_score = float(getattr(face, "det_score", 1.0))

    # Each factor mapped to [0, 1], then averaged
    s_det = np.clip((det_score - 0.5) / 0.4, 0, 1)
    s_size = np.clip(face_size / 112.0, 0, 1)
    s_blur = np.clip(blur / (2 * config.BLUR_THRESHOLD), 0, 1)
    s_pose = 1.0 if yaw is None else float(np.clip(1 - abs(yaw) / 60.0, 0, 1))
    score = float(np.mean([s_det, s_size, s_blur, s_pose]))

    warnings = []
    if face_size < config.MIN_FACE_SIZE:
        warnings.append("Face is very small - result may be unreliable")
    if blur < config.BLUR_THRESHOLD:
        warnings.append("Image is blurry")
    if yaw is not None and abs(yaw) > 35:
        warnings.append("Face is turned sideways")
    if det_score < 0.6:
        warnings.append("Low detector confidence")

    return FaceQuality(det_score, face_size, blur, yaw, score, warnings)


def extract_face(source, model=None) -> FaceResult:
    """
    Detect faces and return the embedding of the LARGEST face
    (the first prototype simply took faces[0], which is arbitrary).
    """
    img = source if isinstance(source, np.ndarray) else read_image(source)
    model = model or get_model()
    faces = model.get(img)
    if not faces:
        raise FaceEngineError("No face detected in the image")

    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    quality = assess_quality(img, face)
    if len(faces) > 1:
        quality.warnings.append(f"{len(faces)} faces found - using the largest one")

    return FaceResult(
        embedding=l2_normalize(face.embedding),
        bbox=[int(v) for v in face.bbox],
        quality=quality,
        num_faces=len(faces),
    )
