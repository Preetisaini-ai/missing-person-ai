"""
Automated tests (no InsightFace model or dataset needed - embeddings are simulated).

    python -m pytest tests -q
"""


import numpy as np
import pytest

import config
from core import database
from core.face_engine import l2_normalize
from core.search import SearchEngine, decide

DIM = 512


def fake_identity(rng, n_photos, noise=0.35):
    base = rng.normal(size=DIM)
    return [l2_normalize(base + noise * rng.normal(size=DIM)) for _ in range(n_photos)]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    database.init_db(path)
    return path


def test_init_db_upgrades_old_schema(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)  # schema of the first prototype
    conn.execute("CREATE TABLE persons (id INTEGER PRIMARY KEY, name TEXT, "
                 "image_path TEXT, embedding TEXT)")
    conn.execute("INSERT INTO persons (name, image_path, embedding) VALUES ('a', 'x', '[1, 0]')")
    conn.commit()
    conn.close()

    database.init_db(path)
    cols = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(persons)")}
    assert {"age", "last_seen_location", "quality", "created_at"} <= cols
    assert database.get_stats(path)["total_photos"] == 1  # data kept


def test_search_finds_correct_identity(db):
    rng = np.random.default_rng(0)
    probes = {}
    for i in range(50):
        photos = fake_identity(rng, 3)
        database.add_person(f"person_{i}", f"p{i}.jpg", photos[0], db_path=db)
        probes[f"person_{i}"] = photos[2]

    engine = SearchEngine(db_path=db)
    correct = sum(engine.search(emb, top_k=1)[0].name == name for name, emb in probes.items())
    assert correct >= 48


def test_multi_photo_identity_is_one_result(db):
    rng = np.random.default_rng(1)
    for e in fake_identity(rng, 3):
        database.add_person("same_person", "x.jpg", e, db_path=db)
    for i in range(5):
        database.add_person(f"other_{i}", "y.jpg", fake_identity(rng, 1)[0], db_path=db)

    for strategy in ("max", "template"):
        res = SearchEngine(db_path=db, strategy=strategy).search(rng.normal(size=DIM), top_k=10)
        names = [m.name for m in res]
        assert len(names) == len(set(names)) == 6
        assert next(m for m in res if m.name == "same_person").photos == 3


def test_unnormalised_old_embeddings_are_handled(db):
    """The first prototype stored raw (un-normalised) embeddings."""
    rng = np.random.default_rng(2)
    e = fake_identity(rng, 2)
    database.add_person("old", "o.jpg", e[0] * 23.7, db_path=db)
    top = SearchEngine(db_path=db).search(e[1] * 5, top_k=1)[0]
    assert top.name == "old" and -1.0 <= top.score <= 1.0


def test_empty_gallery(db):
    assert SearchEngine(db_path=db).search(np.ones(DIM)) == []


def test_decision_rules():
    t, p = config.MATCH_THRESHOLD, config.POSSIBLE_MATCH_THRESHOLD
    assert decide(None) == "no_match"
    assert decide(p - 0.01) == "no_match"
    assert decide((t + p) / 2) == "possible_match"
    assert decide(t + 0.05, quality=0.9) == "match"
    # low-quality query can never be a confident match
    assert decide(t + 0.05, quality=0.1) == "possible_match"


def test_history_and_stats(db):
    database.log_search(query_image="q.jpg", status="match", top_name="a", top_score=0.7,
                        matched_person_id=1, quality=0.8, latency_ms=12.0, db_path=db)
    database.log_search(query_image="q2.jpg", status="no_match", top_name="b", top_score=0.1,
                        matched_person_id=None, quality=0.8, latency_ms=8.0, db_path=db)
    s = database.get_stats(db)
    assert s["total_searches"] == 2 and s["total_matches"] == 1 and s["avg_latency_ms"] == 10.0
    assert database.get_history(db_path=db)[0]["status"] == "no_match"


def test_evaluation_pipeline(tmp_path):
    """Run the full evaluation code on a simulated dataset."""
    from scripts import evaluate

    rng = np.random.default_rng(3)
    people, emb = {}, {}
    for i in range(40):
        photos = fake_identity(rng, 5, noise=0.5)
        people[f"id{i}"] = [f"id{i}/{j}.jpg" for j in range(5)]
        for j, e in enumerate(photos):
            emb[f"id{i}/{j}.jpg"] = (e, float(rng.uniform(0.2, 1.0)))

    pairs = evaluate.make_pairs(people, 200, seed=1)
    assert sum(p[2] for p in pairs) == 100
    cache = evaluate.EmbeddingCache(tmp_path / "c.pkl", lambda p: emb[p])
    m = evaluate.run(people, pairs, cache, tmp_path, max_ids=40, probes_per_id=3)

    assert m["verification"]["auc"] > 0.95
    assert len(m["identification_ablation"]) == 3
    assert m["identification_ablation"][1]["rank1"] >= m["identification_ablation"][0]["rank1"] - 0.05
    for f in ("metrics.json", "results.md", "roc_curve.png", "score_distribution.png",
              "quality_vs_accuracy.png", "cmc_curve.png"):
        assert (tmp_path / f).exists()
