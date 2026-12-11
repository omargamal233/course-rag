"""python scripts/eval_retrieval.py nlp  -> hit-rate of subjects/nlp/eval/qa_testset.jsonl"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from course_rag.config import Settings  # noqa: E402
from course_rag.evaluation import hit_rate  # noqa: E402
from course_rag.registry import SubjectRegistry  # noqa: E402

subject = sys.argv[1] if len(sys.argv) > 1 else "nlp"
registry = SubjectRegistry(Settings.from_env())
print(hit_rate(registry, subject, ROOT / "subjects" / subject / "eval" / "qa_testset.jsonl"))
