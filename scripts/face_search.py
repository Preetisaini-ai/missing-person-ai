"""
Command-line search (kept for backward compatibility with the first version).

    python -m scripts.face_search path/to/photo.jpg
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.database import init_db  # noqa: E402
from core.service import search_image  # noqa: E402


def search_face(image_path, top_k=3):
    """Same name and argument as the old function, now using the new engine."""
    return search_image(str(image_path), top_k=top_k, log=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search a face in the database")
    parser.add_argument("image", help="path to the query image")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    init_db()
    print(json.dumps(search_face(args.image, args.top_k), indent=2))
