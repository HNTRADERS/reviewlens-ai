"""Runs the three techniques and isolates their failures from each other."""

import logging
import time
from collections.abc import Callable, Mapping
from typing import Any
from uuid import uuid4

from .classification import TopicClassifier
from .exceptions import InvalidInputError, ReviewLensError
from .schemas import AnalysisReport, Stage, StageError
from .sentiment import SentimentAnalyzer
from .summarization import Summarizer
from .validation import TextValidator

logger = logging.getLogger(__name__)


class ReviewAnalyzer:
    def __init__(
        self,
        validator: TextValidator,
        sentiment: SentimentAnalyzer,
        summarizer: Summarizer,
        classifier: TopicClassifier,
    ) -> None:
        self._validator = validator
        self._sentiment = sentiment
        self._summarizer = summarizer
        self._classifier = classifier

    def analyze(self, text: object, topics: Mapping[str, str] | None = None) -> AnalysisReport:
        """Validate ``text`` and run every technique on it.

        Pre: none; invalid text is reported by exception.
        Post: each stage has either a result or an error in the report. A failing
            stage never prevents the others from running.
        Raises: InvalidInputError (including UnsupportedLanguageError) when the
            text itself cannot be analysed.
        """
        request_id = uuid4().hex[:12]
        try:
            source = self._validator.validate(text)
        except InvalidInputError as error:
            logger.info("input_rejected", extra={"request_id": request_id, "code": error.code})
            raise

        stages: dict[Stage, Callable[[], Any]] = {
            Stage.SENTIMENT: lambda: self._sentiment.analyze(source),
            Stage.SUMMARY: lambda: self._summarizer.summarize(source),
            Stage.CLASSIFICATION: lambda: self._classifier.classify(source, topics),
        }
        results: dict[str, Any] = {}
        errors: dict[Stage, StageError] = {}
        durations: dict[Stage, float] = {}
        for stage, run in stages.items():
            started = time.perf_counter()
            try:
                results[stage.value] = run()
            except Exception as error:  # isolation boundary: one stage must not stop the rest
                errors[stage] = self._describe(error, stage, request_id)
            durations[stage] = round((time.perf_counter() - started) * 1000, 1)

        logger.info(
            "analysis_finished",
            extra={
                "request_id": request_id,
                "char_count": source.char_count,
                "failed_stages": [stage.value for stage in errors],
                "stage_ms": {stage.value: ms for stage, ms in durations.items()},
            },
        )
        return AnalysisReport(source=source, errors=errors, durations_ms=durations, **results)

    @staticmethod
    def _describe(error: Exception, stage: Stage, request_id: str) -> StageError:
        """Log ``error`` without user text and return its user-safe form."""
        if isinstance(error, ReviewLensError):
            described, detail = StageError(error.code, str(error)), error.detail
        else:
            described = StageError("internal_error", "Something went wrong during this analysis.")
            detail = type(error).__name__
        expected = isinstance(error, InvalidInputError)
        logger.log(
            logging.INFO if expected else logging.ERROR,
            "stage_failed",
            extra={
                "request_id": request_id,
                "stage": stage.value,
                "code": described.code,
                "detail": detail,
            },
        )
        return described
