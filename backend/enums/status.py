from enum import Enum


class ExtractionStatus(str, Enum):
    """Enum for document extraction status."""

    PENDING = "pending"
    SUCCESS = "success"
    FAILURE = "failure"
    NO_CONTENT = "no_content"
