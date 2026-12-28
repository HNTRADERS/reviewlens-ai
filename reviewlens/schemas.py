"""Immutable result types. Constructors enforce the output invariants."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

SCORE_SUM_TOLERANCE = 0.01


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class Stage(StrEnum):
    SENTIMENT = "sentiment"
    SUMMARY = "summary"
    CLASSIFICATION = "classification"


def _check_distribution(scores: Mapping[str, float]) -> None:
    """Raise ValueError unless ``scores`` is a probability distribution."""
    if not all(math.isfinite(s) and 0 <= s <= 1 for s in scores.values()):
        raise ValueError("scores must lie in [0, 1]")
    if abs(sum(scores.values()) - 1) > SCORE_SUM_TOLERANCE:
        raise ValueError("scores must sum to 1")


@dataclass(frozen=True, slots=True)
class ValidatedText:
    """Text that passed validation. Create it with ``TextValidator.validate``."""

    text: str
    word_count: int
    language: str  # "en", or "und" when the text is too short to tell

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(frozen=True, slots=True)
class SegmentSentiment:
    text: str
    label: Sentiment
    confidence: float


@dataclass(frozen=True, slots=True)
class SentimentResult:
    """Invariants: scores form a distribution; ``label`` has the highest score."""

    label: Sentiment
    scores: Mapping[Sentiment, float]
    is_mixed: bool = False
    segments: tuple[SegmentSentiment, ...] = ()

    def __post_init__(self) -> None:
        if set(self.scores) != set(Sentiment):
            raise ValueError("scores must cover exactly the three sentiments")
        _check_distribution(self.scores)
        if self.scores[self.label] != max(self.scores.values()):
            raise ValueError("label must have the highest score")

    @property
    def confidence(self) -> float:
        return self.scores[self.label]


@dataclass(frozen=True, slots=True)
class SummaryResult:
    """Invariant: ``summary`` is not blank."""

    summary: str
    source_word_count: int

    def __post_init__(self) -> None:
        if not self.summary.strip():
            raise ValueError("summary must not be blank")

    @property
    def word_count(self) -> int:
        return len(self.summary.split())


@dataclass(frozen=True, slots=True)
class TopicScore:
    topic: str
    score: float


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Invariants: ``ranked`` is a distribution in descending score order."""

    ranked: tuple[TopicScore, ...]
    is_confident: bool

    def __post_init__(self) -> None:
        if len(self.ranked) < 2:
            raise ValueError("at least two topics are required")
        _check_distribution({t.topic: t.score for t in self.ranked})
        scores = [t.score for t in self.ranked]
        if scores != sorted(scores, reverse=True):
            raise ValueError("topics must be ranked by score")

    @property
    def topic(self) -> str:
        return self.ranked[0].topic

    @property
    def confidence(self) -> float:
        return self.ranked[0].score


@dataclass(frozen=True, slots=True)
class StageError:
    """A user-safe description of why one technique produced no result."""

    code: str
    message: str


@dataclass(frozen=True, slots=True)
class AnalysisReport:
    """Invariant: every stage has either a result or an error, never both."""

    source: ValidatedText
    sentiment: SentimentResult | None = None
    summary: SummaryResult | None = None
    classification: ClassificationResult | None = None
    errors: Mapping[Stage, StageError] = field(default_factory=dict)
    durations_ms: Mapping[Stage, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for stage in Stage:
            if (getattr(self, stage.value) is None) != (stage in self.errors):
                raise ValueError(f"{stage} needs exactly one of a result or an error")

    @property
    def is_complete(self) -> bool:
        return not self.errors
