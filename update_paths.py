"""
Fix image paths stored in the database after moving the dataset folder.

    python update_paths.py "D:\\old\\lfw_funneled" "E:\\datasets\\lfw_funneled"
"""

import argparse

from core.database import connect

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old_prefix")
    parser.add_argument("new_prefix")
    parser.add_argument("--dry-run", action="store_true", help="only count affected rows")
    args = parser.parse_args()

    with connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM persons WHERE image_path LIKE ?",
                         (args.old_prefix + "%",)).fetchone()[0]
        print(f"Rows with old prefix: {n}")
        if n and not args.dry_run:
            conn.execute("UPDATE persons SET image_path = ? || substr(image_path, ?) "
                         "WHERE image_path LIKE ?",
                         (args.new_prefix, len(args.old_prefix) + 1, args.old_prefix + "%"))
            print("Paths updated.")
