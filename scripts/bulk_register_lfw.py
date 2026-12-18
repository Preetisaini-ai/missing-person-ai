"""
Register persons from an LFW-style dataset (one sub-folder per person).

    python -m scripts.bulk_register_lfw --dataset "D:\\dwonload\\project\\lfw_funneled"
    python -m scripts.bulk_register_lfw --images-per-person 2 --max-persons 500

Already registered photos are skipped, so the script can be re-run safely.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm  # noqa: E402

import config  # noqa: E402
from core import database  # noqa: E402
from core.face_engine import FaceEngineError, extract_face, get_model  # noqa: E402


def scan_dataset(root: Path) -> dict:
    people = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(str(f) for f in folder.iterdir()
                        if f.suffix.lower() in config.ALLOWED_EXTENSIONS)
        if images:
            people[folder.name] = images
    return people


def main() -> None:
    ap = argparse.ArgumentParser(description="Bulk-register an LFW-style dataset")
    ap.add_argument("--dataset", type=Path, default=config.DATASET_DIR)
    ap.add_argument("--images-per-person", type=int, default=1,
                    help="photos to enrol per person (multi-image enrolment)")
    ap.add_argument("--max-persons", type=int, default=None)
    args = ap.parse_args()

    if not args.dataset.is_dir():
        sys.exit(f"Dataset folder not found: {args.dataset}")

    database.init_db()
    with database.connect() as conn:
        done = {row[0] for row in conn.execute("SELECT image_path FROM persons")}

    people = scan_dataset(args.dataset)
    if args.max_persons:
        people = dict(list(people.items())[: args.max_persons])
    print(f"Identities found: {len(people)}")

    model = get_model()
    registered = skipped = failed = 0
    for name, images in tqdm(people.items(), desc="Registering"):
        for path in images[: args.images_per_person]:
            if path in done:
                skipped += 1
                continue
            try:
                face = extract_face(path, model=model)
            except FaceEngineError:
                failed += 1
                continue
            database.add_person(name, path, face.embedding, quality=face.quality.score)
            registered += 1

    print(f"\nRegistered: {registered} | already present: {skipped} | no face: {failed}")
    print(database.get_stats())


if __name__ == "__main__":
    main()
