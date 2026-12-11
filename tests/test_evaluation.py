from course_rag.config import ROOT
from course_rag.evaluation import hit_rate


def test_retrieval_hit_rate_on_sample_testset(registry):
    res = hit_rate(registry, "nlp", ROOT / "subjects" / "nlp" / "eval" / "qa_testset.jsonl", k=4)
    assert res["questions"] == 7 and res["hit_rate"] >= 0.7, res
