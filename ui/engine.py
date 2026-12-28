"""Owns the single shared analyzer and tracks whether its models are usable."""

import logging
from collections.abc import Callable
from enum import StrEnum
from threading import Lock, Thread
from typing import Protocol

from reviewlens import AnalysisReport, create_analyzer
from reviewlens.schemas import Stage

logger = logging.getLogger("reviewlens.ui")

MODEL_UNAVAILABLE = "model_unavailable"

# Long enough to exercise the summarizer, so every model is loaded.
WARM_UP_TEXT = (
    "The lectures are well organised and the teachers explain each topic clearly. "
    "However, the booking website often stops working, and the office takes days to reply. "
    "The rooms are clean and quiet, although the building closes early in the evening, "
    "which is difficult for people who work during the day."
)


class CapacityError(Exception):
    """The host has no computing time to spare. The message is safe to show."""


class Analyzer(Protocol):
    def analyze(self, text: object) -> AnalysisReport: ...


class EngineState(StrEnum):
    LOADING = "loading"
    READY = "ready"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


class AnalysisEngine:
    """Invariant: exactly one analyzer is created, so models load at most once."""

    def __init__(
        self, factory: Callable[[], Analyzer] = create_analyzer, *, preloaded: bool = False
    ) -> None:
        """With ``preloaded`` the factory has loaded the models, so ``start`` is not needed."""
        self._analyzer = factory()
        self._lock = Lock()
        self._warm_up_thread: Thread | None = None
        self._warmed_up = preloaded
        self._broken: set[Stage] = set()

    def start(self) -> Thread:
        """Load the models in the background. Later calls return the same thread."""
        with self._lock:
            if self._warm_up_thread is None:
                self._warm_up_thread = Thread(target=self._warm_up, name="warm-up", daemon=True)
                self._warm_up_thread.start()
            return self._warm_up_thread

    @property
    def state(self) -> EngineState:
        with self._lock:
            if not self._warmed_up:
                return EngineState.LOADING
            if not self._broken:
                return EngineState.READY
            if len(self._broken) == len(Stage):
                return EngineState.UNAVAILABLE
            return EngineState.DEGRADED

    def analyze(self, text: object) -> AnalysisReport:
        """Analyze ``text`` with the shared models.

        A model that failed to load is retried by the backend on each request, so
        the state recovers by itself. Raises: InvalidInputError, CapacityError.
        """
        report = self._analyzer.analyze(text)
        self._record(report)
        return report

    def _warm_up(self) -> None:
        try:
            self.analyze(WARM_UP_TEXT)
        except Exception as error:
            logger.error("warm_up_failed", extra={"detail": type(error).__name__})
            with self._lock:
                self._broken = set(Stage)
        finally:
            with self._lock:
                self._warmed_up = True

    def _record(self, report: AnalysisReport) -> None:
        with self._lock:
            for stage in Stage:
                error = report.errors.get(stage)
                if error is None:
                    self._broken.discard(stage)
                elif error.code == MODEL_UNAVAILABLE:
                    self._broken.add(stage)
                # Any other error (such as text too short) says nothing about the model.
