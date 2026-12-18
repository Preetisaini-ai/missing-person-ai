"""API tests with a fake face model (no InsightFace download needed)."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


class FakeModel:
    """Returns one 'face' whose embedding depends on the image colour."""

    def get(self, img):
        if img.mean() < 5:  # black image -> no face
            return []
        rng = np.random.default_rng(int(img[0, 0, 0]))
        return [SimpleNamespace(bbox=np.array([10, 10, 150, 150]), det_score=0.95,
                                embedding=rng.normal(size=512), pose=np.array([0, 5, 0]))]


def jpg(value):
    img = np.full((200, 200, 3), value, np.uint8)
    if value:
        cv2.putText(img, "x", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5)
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    import config
    from core import face_engine, search

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "api.db")
    monkeypatch.setattr(config, "GALLERY_DIR", tmp_path)
    monkeypatch.setattr(face_engine, "get_model", lambda: FakeModel())
    monkeypatch.setattr(search, "_engine", None)

    from backend import main
    monkeypatch.setattr(main, "QUERY_DIR", tmp_path)
    with TestClient(main.app) as c:
        yield c


def test_register_search_history(client):
    r = client.post("/register", files={"file": ("a.jpg", jpg(100))},
                    data={"name": "Asha Verma", "age": 14, "last_seen_location": "Jalandhar"})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    client.post("/register", files={"file": ("b.jpg", jpg(180))}, data={"name": "Ravi"})

    res = client.post("/search", files={"file": ("q.jpg", jpg(100))}).json()
    assert res["status"] in ("match", "possible_match")
    assert res["matches"][0]["name"] == "Asha Verma"

    assert client.get(f"/persons/{pid}").json()["last_seen_location"] == "Jalandhar"
    assert client.get(f"/persons/{pid}/image").status_code == 200

    stats = client.get("/dashboard").json()
    assert stats["total_registered"] == 2 and stats["total_searches"] == 1  # old bug fixed
    assert len(client.get("/history").json()["history"]) == 1


def test_errors(client):
    assert client.post("/register", files={"file": ("a.jpg", jpg(0))},
                       data={"name": "x"}).status_code == 422          # no face
    assert client.post("/search", files={"file": ("a.txt", b"hi")}).status_code == 400
    assert client.post("/search", files={"file": ("a.jpg", jpg(0))}).json()["status"] == "error"
    assert client.get("/persons/999").status_code == 404
