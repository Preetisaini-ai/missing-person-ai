"""
High-level operations used by the API, the CLI scripts and the tests:
register a person and search with an image.
"""

from __future__ import annotations

import time
from typing import Optional

from core import database
from core.face_engine import FaceEngineError, extract_face
from core.search import decide, get_engine


def search_image(source, top_k: Optional[int] = None, log: bool = True,
                 query_image: str = "") -> dict:
    """Search the gallery with an image path or raw image bytes."""
    start = time.perf_counter()
    try:
        face = extract_face(source)
    except FaceEngineError as exc:
        return {"status": "error", "message": str(exc)}

    matches = get_engine().search(face.embedding, top_k=top_k)
    top = matches[0] if matches else None
    status = decide(top.score if top else None, face.quality.score)
    latency_ms = (time.perf_counter() - start) * 1000

    if log:
        database.log_search(
            query_image=query_image or (source if isinstance(source, str) else ""),
            status=status,
            top_name=top.name if top else None,
            top_score=top.score if top else None,
            matched_person_id=top.person_id if top and status == "match" else None,
            quality=face.quality.score,
            latency_ms=latency_ms,
        )

    return {
        "status": status,
        "matches": [m.to_dict() for m in matches],
        "quality": face.quality.to_dict(),
        "faces_in_image": face.num_faces,
        "latency_ms": round(latency_ms, 1),
    }


def register_person(source, name: str, image_path: str, **details) -> dict:
    """Detect the face, store its embedding and refresh the search cache."""
    name = (name or "").strip()
    if not name:
        return {"status": "error", "message": "Name is required"}
    try:
        face = extract_face(source)
    except FaceEngineError as exc:
        return {"status": "error", "message": str(exc)}

    person_id = database.add_person(name, image_path, face.embedding,
                                    quality=face.quality.score, **details)
    get_engine().reload()
    return {"status": "registered", "id": person_id, "name": name,
            "quality": face.quality.to_dict()}
