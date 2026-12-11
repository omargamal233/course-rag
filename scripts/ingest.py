"""Index one or more subjects:  python scripts/ingest.py nlp   |   python scripts/ingest.py --all

With the embedded local Qdrant store, stop the API first (only one process may open the folder),
or set QDRANT_URL / call POST /subjects/{id}/ingest on the running service instead.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from course_rag.config import Settings  # noqa: E402
from course_rag.registry import SubjectRegistry  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("subjects", nargs="*")
parser.add_argument("--all", action="store_true")
args = parser.parse_args()

registry = SubjectRegistry(Settings.from_env())
ids = [s.id for s in registry.list_info()] if args.all else args.subjects
if not ids:
    parser.error("give subject ids or --all")
for sid in ids:
    print(registry.ingest(sid))
