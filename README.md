# Missing Person Identification System using Deep Face Recognition

An end-to-end system that helps find missing persons by matching a photo
(e.g. from a phone or a CCTV frame) against a database of registered missing
persons. It uses a deep face-recognition model (RetinaFace + ArcFace), a
fast vectorised similarity search, and a **quality-aware decision rule** that
sends uncertain matches to a human instead of giving false confirmations.

> MTech (Artificial Intelligence) project, NIT Jalandhar

---

## Key features

| Feature | Description |
|---|---|
| Deep face recognition | RetinaFace detection, 5-point alignment, 512-d ArcFace (ResNet-100) embeddings via InsightFace `buffalo_l` |
| Fast gallery search | All embeddings kept in one L2-normalised matrix; one search ≈ 3 ms for 13k photos on CPU |
| Multi-image enrolment | A person can have several photos; scores are fused (`max` or mean `template`) |
| Face-quality assessment | Detector confidence, face size, sharpness (variance of Laplacian), head pose (yaw) |
| Three-level decision | `match` / `possible_match` / `no_match`; low-quality queries are never auto-confirmed |
| Evaluation module | ROC, AUC, EER, TAR@FAR, data-driven threshold, Rank-1/Rank-5, CMC, quality analysis, ablation |
| REST API + Web UI | FastAPI backend (Swagger docs) and Streamlit frontend: dashboard, search, register, history, evaluation |
| Tested | Unit and API tests that run without the model (simulated embeddings) |

---

## System architecture

```mermaid
flowchart LR
    A[Query photo] --> B[RetinaFace<br/>detection]
    B --> C[Alignment +<br/>ArcFace 512-d]
    B --> Q[Quality check<br/>size, blur, pose]
    C --> D[L2-normalised<br/>embedding]
    D --> E[Cosine search over<br/>gallery matrix]
    G[(SQLite<br/>persons)] --> E
    E --> F[Fuse photos per<br/>identity: max / template]
    F --> H{Decision}
    Q --> H
    H -->|score ≥ T and good quality| M[Match]
    H -->|between thresholds or low quality| P[Possible match<br/>human verification]
    H -->|score < T_low| N[No match]
```

## Methodology

1. **Detection & alignment** – RetinaFace finds faces; the largest face is
   used and aligned with 5 facial landmarks.
2. **Embedding** – ArcFace maps the aligned face to a 512-d vector; vectors
   are L2-normalised so cosine similarity is a dot product.
3. **Search** – similarity between the query and every gallery photo is
   computed in one matrix–vector product. Photos of the same person are
   fused: `max` (best photo) or `template` (mean embedding).
4. **Quality score** – `q = mean(s_det, s_size, s_blur, s_pose) ∈ [0, 1]`.
5. **Decision** – with thresholds `T` (match) and `T_low` (possible match):

   | condition | output |
   |---|---|
   | `s < T_low` | no_match |
   | `T_low ≤ s < T` | possible_match |
   | `s ≥ T` and `q < q_min` | possible_match (needs verification) |
   | `s ≥ T` and `q ≥ q_min` | match |

   `T` is chosen from data by the evaluation script (threshold with the best
   verification accuracy) instead of a hand-picked value.

---

## Project structure

```
missing-person-ai/
├── config.py               # all paths, thresholds and settings (env-overridable)
├── core/
│   ├── face_engine.py      # detection, embedding, quality assessment
│   ├── search.py           # vectorised search, multi-photo fusion, decision rule
│   ├── database.py         # SQLite schema, auto-upgrade of old DB, queries
│   └── service.py          # register_person() and search_image()
├── backend/main.py         # FastAPI REST API
├── frontend/app.py         # Streamlit web interface
├── scripts/
│   ├── bulk_register_lfw.py  # register an LFW-style dataset
│   ├── evaluate.py           # experiments, metrics and plots
│   └── face_search.py        # command-line search
├── database/init_db.py     # create / upgrade the database
├── tests/                  # pytest unit + API tests
├── results/                # metrics.json, results.md, plots (created by evaluate)
└── ai/                     # first prototype scripts (reference only)
```

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python -m database.init_db       # creates or upgrades database/missing_persons.db
```

The InsightFace model (~280 MB) downloads automatically on first use.
Paths can be changed in `config.py` or with environment variables, e.g.
`set MPAI_DATASET_DIR=D:\datasets\lfw_funneled`.

## Usage

```bash
# 1. (optional) register the LFW dataset as the gallery
python -m scripts.bulk_register_lfw --dataset "D:\dwonload\project\lfw_funneled"

# 2. start the API   ->  http://127.0.0.1:8000/docs
uvicorn backend.main:app --reload

# 3. start the web app (new terminal)
streamlit run frontend/app.py

# command-line search
python -m scripts.face_search path\to\photo.jpg

# tests
python -m pytest tests -q
```

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | status and gallery size |
| GET | `/dashboard` | statistics |
| POST | `/search` | upload a photo, get ranked candidates + quality report |
| POST | `/register` | register a missing person (photo + details) |
| GET | `/persons`, `/persons/{id}`, `/persons/{id}/image` | browse the gallery |
| GET | `/history` | past searches |

---

## Evaluation

```bash
python -m scripts.evaluate --dataset "D:\dwonload\project\lfw_funneled"
# quicker:   --n-pairs 600 --max-ids 150
# official LFW protocol:   --pairs pairs.txt
```

Dataset: **Labeled Faces in the Wild (LFW)** – 13,233 images of 5,749 people.

Experiments:

1. **Verification** – balanced same/different pairs → accuracy, AUC, EER,
   TAR@FAR = 1% and 0.1%, best threshold.
2. **Effect of face quality** – accuracy for low / medium / high quality
   pairs, and accuracy when the lowest-quality pairs are rejected.
3. **Identification (ablation)** – Rank-1 / Rank-5 / CMC with
   1 vs 2 enrolment photos and `max` vs `template` fusion, on the same probes.

Results are written to `results/results.md` and shown in the **Evaluation**
tab of the web app.

### Results

_Run the evaluation and paste `results/results.md` here._

| Accuracy | AUC | EER | Rank-1 (1 photo) | Rank-1 (2 photos) |
|---|---|---|---|---|
| – | – | – | – | – |

---

## Changes from the first prototype

* Fixed: search history was never saved (status check mismatch), uploads
  overwrote each other, UI depended on absolute local image paths.
* Removed duplicated search code (3 copies with different thresholds) and
  the second database; one configurable library is used everywhere.
* Search is vectorised and the model is loaded once (was: JSON parsing and
  sklearn call per row on every request).
* Added registration API/UI, person details, multi-photo enrolment,
  face-quality checks, three-level decision, evaluation module, tests.

## Limitations and future work

* LFW faces are mostly frontal celebrity photos; performance on CCTV or
  age-progressed photos (children missing for years) will be lower.
  Age-invariant recognition (e.g. testing on the AgeDB / CACD datasets) is a
  natural next step.
* For millions of records, replace the in-memory matrix with an ANN index
  (FAISS / HNSW).
* Add liveness / anti-spoofing and video (CCTV stream) input.

## Ethical note

Face data is sensitive personal data. In a real deployment the system should
be used only by authorised agencies, with consent of the family, encrypted
storage, audit logs, and **mandatory human verification** of every match – the
`possible_match` state exists for this reason.
