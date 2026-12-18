"""
Identity search over the registered gallery.

Improvements over the first prototype
-------------------------------------
* All embeddings are loaded ONCE into an L2-normalised NumPy matrix, so a
  search is one matrix-vector product (milliseconds for ~13k photos)
  instead of parsing JSON and calling sklearn for every row.
* Several photos of the same person are combined (multi-image enrolment):
    - "max":      identity score = best score over that person's photos
    - "template": identity score = similarity to the mean embedding
* Three-way decision using two thresholds and the face-quality score:
    match / possible_match / no_match
  A low-quality query can never give a confident "match"; it is downgraded
  to "possible_match" so a human verifies it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

import config
from core import database
from core.face_engine import l2_normalize


@dataclass
class Match:
    person_id: int
    name: str
    score: float
    photos: int

    def to_dict(self) -> dict:
        return {"id": self.person_id, "name": self.name,
                "score": round(float(self.score), 4), "photos": self.photos}


def decide(top_score: Optional[float], quality: Optional[float] = None,
           match_threshold: float = None, possible_threshold: float = None) -> str:
    match_threshold = config.MATCH_THRESHOLD if match_threshold is None else match_threshold
    possible_threshold = (config.POSSIBLE_MATCH_THRESHOLD
                          if possible_threshold is None else possible_threshold)
    if top_score is None or top_score < possible_threshold:
        return "no_match"
    if top_score >= match_threshold:
        if quality is not None and quality < config.LOW_QUALITY_SCORE:
            return "possible_match"
        return "match"
    return "possible_match"


class SearchEngine:
    def __init__(self, db_path=None, strategy: str = "max"):
        if strategy not in ("max", "template"):
            raise ValueError("strategy must be 'max' or 'template'")
        self.db_path = db_path
        self.strategy = strategy
        self._lock = threading.Lock()
        self._loaded = False

    # ------------------------------------------------------------ cache
    def reload(self) -> None:
        ids, names, matrix = database.load_embeddings(self.db_path)
        with self._lock:
            self.ids = np.asarray(ids, dtype=np.int64)
            self.names = np.asarray(names, dtype=object)
            self.matrix = l2_normalize(matrix) if len(matrix) else matrix
            # group photo rows by identity name
            self.identities, self.row_to_identity = (
                np.unique(self.names, return_inverse=True) if len(names)
                else (np.asarray([], dtype=object), np.asarray([], dtype=np.int64)))
            self.photo_counts = np.bincount(self.row_to_identity,
                                            minlength=len(self.identities))
            if len(names):
                sums = np.zeros((len(self.identities), self.matrix.shape[1]), np.float32)
                np.add.at(sums, self.row_to_identity, self.matrix)
                self.templates = l2_normalize(sums)
            else:
                self.templates = np.zeros((0, 512), np.float32)
            self._loaded = True

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.reload()

    def add(self, person_id: int, name: str, embedding: np.ndarray) -> None:
        """Called after a new registration; a full reload keeps it simple."""
        self.reload()

    @property
    def size(self) -> int:
        self._ensure_loaded()
        return int(len(self.ids))

    # ------------------------------------------------------------ search
    def search(self, query_embedding: np.ndarray, top_k: int = None) -> List[Match]:
        self._ensure_loaded()
        top_k = top_k or config.TOP_K
        if len(self.ids) == 0:
            return []
        q = l2_normalize(query_embedding).reshape(-1)

        with self._lock:
            photo_scores = self.matrix @ q  # cosine similarity for every photo
            n_id = len(self.identities)
            if self.strategy == "template":
                id_scores = self.templates @ q
                best_rows = np.full(n_id, -1, dtype=np.int64)
                order = np.argsort(-photo_scores)
                for row in order:  # representative row = best photo of that identity
                    ident = self.row_to_identity[row]
                    if best_rows[ident] < 0:
                        best_rows[ident] = row
            else:
                id_scores = np.full(n_id, -np.inf, dtype=np.float32)
                np.maximum.at(id_scores, self.row_to_identity, photo_scores)
                best_rows = np.full(n_id, -1, dtype=np.int64)
                is_best = photo_scores >= id_scores[self.row_to_identity] - 1e-7
                for row in np.nonzero(is_best)[0]:
                    ident = self.row_to_identity[row]
                    if best_rows[ident] < 0:
                        best_rows[ident] = row

            k = min(top_k, n_id)
            top = np.argpartition(-id_scores, k - 1)[:k]
            top = top[np.argsort(-id_scores[top])]
            return [Match(person_id=int(self.ids[best_rows[i]]),
                          name=str(self.identities[i]),
                          score=float(id_scores[i]),
                          photos=int(self.photo_counts[i])) for i in top]


_engine: Optional[SearchEngine] = None


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine()
    return _engine
