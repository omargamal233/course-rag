class CourseRagError(Exception):
    """Base class for expected, user-facing errors."""


class SubjectNotFound(CourseRagError):
    """The requested subject_id has no subject.yaml."""


class SubjectNotIngested(CourseRagError):
    """The subject exists but its documents have not been indexed yet."""


class NoMaterial(CourseRagError):
    """Nothing in the subject's documents matched the request (e.g. an unknown document filter)."""


class GenerationError(CourseRagError):
    """The LLM could not produce valid structured output."""
