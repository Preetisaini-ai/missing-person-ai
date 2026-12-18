"""
Quick manual check:  python test_search.py path/to/photo.jpg
(For the automated tests run:  python -m pytest tests)
"""

import json
import sys

from scripts.face_search import search_face

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python test_search.py path/to/photo.jpg")
    print(json.dumps(search_face(sys.argv[1]), indent=2))
