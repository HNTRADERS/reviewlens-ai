"""Typed errors.

``str(error)`` is always safe to show to a user. Technical information goes in
``detail``, which is only written to the log and must never contain user text.
"""


class ReviewLensError(Exception):
    """Base class for every error raised deliberately by this package."""

    code = "error"

    def __init__(self, message: str, *, code: str | None = None, detail: str = "") -> None:
        super().__init__(message)
        self.code = code or type(self).code
        self.detail = detail


class ConfigurationError(ReviewLensError):
    """Settings or topic definitions are invalid."""

    code = "invalid_configuration"


class InvalidInputError(ReviewLensError):
    """The supplied text violates a documented precondition."""

    code = "invalid_input"


class UnsupportedLanguageError(InvalidInputError):
    """The text is in a language the models were not trained for."""

    code = "unsupported_language"


class ModelLoadError(ReviewLensError):
    """A model could not be downloaded or initialised."""

    code = "model_unavailable"


class InferenceError(ReviewLensError):
    """A loaded model failed or returned unusable output."""

    code = "inference_failed"
