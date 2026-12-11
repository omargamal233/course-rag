import pytest

from course_rag.errors import SubjectNotFound
from course_rag.subjects import get_subject, load_subjects


def test_loads_real_subjects_and_ignores_template(settings):
    subjects = load_subjects(settings.subjects_dir)
    assert set(subjects) == {"nlp", "databases"}
    assert subjects["nlp"].collection == "nlp"           # defaults to the id
    assert subjects["nlp"].documents_dir.name == "documents"


def test_folder_name_must_match_id(settings):
    (settings.subjects_dir / "nlp" / "subject.yaml").write_text("id: other\nname: X\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_subjects(settings.subjects_dir)


def test_unknown_subject(settings):
    with pytest.raises(SubjectNotFound):
        get_subject(load_subjects(settings.subjects_dir), "chemistry")
