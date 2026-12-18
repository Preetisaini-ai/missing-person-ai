import cv2
import sqlite3
import json
import numpy as np
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

app = FaceAnalysis()
app.prepare(ctx_id=0)

def search_face(image_path):

    img = cv2.imread(image_path)

    if img is None:
        return {"status": "error", "message": "Image not found"}

    faces = app.get(img)

    if len(faces) == 0:
        return {"status": "error", "message": "No face detected"}

    query_embedding = faces[0].embedding.reshape(1, -1)

    conn = sqlite3.connect("../ai/missing_persons.db")
    cursor = conn.cursor()

    cursor.execute(
        "SELECT name, image_path, embedding FROM persons"
    )
    records = cursor.fetchall()

    best_name = None
    best_image = None
    best_score = -1

    for name, stored_image_path, embedding_json in records:

        embedding = np.array(
            json.loads(embedding_json)
        ).reshape(1, -1)

        score = cosine_similarity(
            query_embedding,
            embedding
        )[0][0]

        if score > best_score:
            best_score = score
            best_name = name
            best_image = stored_image_path

    conn.close()

    if best_score > 0.6:
        return {
            "status": "match",
            "name": best_name,
            "image_path": best_image,
            "score": float(best_score)
        }

    return {
        "status": "no_match",
        "score": float(best_score)
    }