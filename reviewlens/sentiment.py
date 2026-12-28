"""Sentiment analysis with mixed-opinion detection."""

import re
from collections.abc import Mapping

from .config import Settings
from .models import LazyModel, SentimentModel, require_token_limit, run_inference
from .schemas import SegmentSentiment, Sentiment, SentimentResult, ValidatedText

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_CONTRAST = re.compile(
    r"[,;]?\s+(?=(?:but|however|although|though|whereas|yet)\b)|;\s+", re.IGNORECASE
)
_MIN_SEGMENT_WORDS = 2


def split_segments(text: str) -> list[str]:
    """Split text into sentences, and sentences at contrasting conjunctions.

    Post: segments are non-blank, in order, and at least two words long.
    """
    parts = (part.strip() for s in _SENTENCE_END.split(text) for part in _CONTRAST.split(s))
    return [part for part in parts if len(part.split()) >= _MIN_SEGMENT_WORDS]


def _to_scores(raw: Mapping[str, float]) -> dict[Sentiment, float]:
    return {Sentiment(label): score for label, score in raw.items()}


class SentimentAnalyzer:
    def __init__(self, model: LazyModel[SentimentModel], settings: Settings) -> None:
        self._model = model
        self._mixed_threshold = settings.mixed_segment_confidence

    def analyze(self, source: ValidatedText) -> SentimentResult:
        """Return the overall sentiment and whether opinions conflict.

        Pre: ``source`` was produced by TextValidator.
        Post: scores cover all three labels, lie in [0, 1] and sum to 1. The
            label is the model's own; ``is_mixed`` never overrides it.
        Raises: InvalidInputError, ModelLoadError, InferenceError.
        """
        model = self._model.get()
        return run_inference(lambda: self._analyze(model, source.text))

    def _analyze(self, model: SentimentModel, text: str) -> SentimentResult:
        require_token_limit(model, text)
        segments = split_segments(text)
        if len(segments) < 2:
            segments = []  # a single segment only repeats the overall result

        # Scored separately: in one batch every short segment would be padded to
        # the length of the full text, which is several times slower.
        overall = _to_scores(model.predict([text])[0])
        per_segment = map(_to_scores, model.predict(segments) if segments else [])
        details = tuple(
            SegmentSentiment(segment, label := max(scores, key=scores.__getitem__), scores[label])
            for segment, scores in zip(segments, per_segment, strict=True)
        )
        strong = {s.label for s in details if s.confidence >= self._mixed_threshold}
        return SentimentResult(
            label=max(overall, key=overall.__getitem__),
            scores=overall,
            is_mixed={Sentiment.POSITIVE, Sentiment.NEGATIVE} <= strong,
            segments=details,
        )
