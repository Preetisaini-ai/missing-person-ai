"""
REST API for the Missing Person Identification System.

Run from the project root:
    uvicorn backend.main:app --reload

Interactive docs: http://127.0.0.1:8000/docs
"""

import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402

import config  # noqa: E402
from core import database  # noqa: E402
from core.search import get_engine  # noqa: E402
from core.service import register_person, search_image  # noqa: E402

MAX_UPLOAD_MB = 10
QUERY_DIR = config.UPLOAD_DIR / "queries"
QUERY_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(_app):
    database.init_db()
    get_engine().reload()  # load all embeddings into memory once
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Missing Person Identification API",
    description="Face-recognition based search over a gallery of registered missing persons "
                "(RetinaFace detection + ArcFace embeddings + cosine similarity).",
    version="2.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


def _save_upload(file: UploadFile, folder: Path) -> tuple:
    """Validate and store an upload under a unique name (no overwriting)."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'")
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
    path = folder / f"{uuid.uuid4().hex}{ext}"
    path.write_bytes(data)
    return data, path


@app.get("/")
def home():
    return {"message": "Missing Person AI Backend Running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "gallery_photos": get_engine().size}


@app.get("/dashboard")
def dashboard():
    return database.get_stats()


@app.post("/search")
@app.post("/search/", include_in_schema=False)
def search(file: UploadFile = File(...), top_k: int = Form(config.TOP_K)):
    data, path = _save_upload(file, QUERY_DIR)
    return search_image(data, top_k=top_k, query_image=str(path))


@app.post("/register")
def register(file: UploadFile = File(...),
             name: str = Form(...),
             age: Optional[int] = Form(None),
             gender: Optional[str] = Form(None),
             last_seen_location: Optional[str] = Form(None),
             contact: Optional[str] = Form(None),
             notes: Optional[str] = Form(None)):
    data, path = _save_upload(file, config.GALLERY_DIR)
    result = register_person(data, name, str(path), age=age, gender=gender,
                             last_seen_location=last_seen_location,
                             contact=contact, notes=notes)
    if result["status"] == "error":
        path.unlink(missing_ok=True)
        raise HTTPException(422, result["message"])
    return result


@app.get("/persons")
def persons(q: str = "", limit: int = 50, offset: int = 0):
    return {"persons": database.list_persons(limit=limit, offset=offset, query=q)}


@app.get("/persons/{person_id}")
def person(person_id: int):
    record = database.get_person(person_id)
    if not record:
        raise HTTPException(404, "Person not found")
    return record


@app.get("/persons/{person_id}/image")
def person_image(person_id: int):
    """Serve the registered photo so the frontend does not need local file paths."""
    record = database.get_person(person_id)
    if not record or not Path(record["image_path"]).is_file():
        raise HTTPException(404, "Image not available")
    return FileResponse(record["image_path"])


@app.get("/history")
def history(limit: int = 200):
    return {"history": database.get_history(limit)}
