"""Text summarization."""

import re

from .config import Settings
from .exceptions import InvalidInputError
from .models import LazyModel, SummaryModel, require_token_limit, run_inference
from .schemas import SummaryResult, ValidatedText

_LENGTH_RATIO = 0.75  # a summary may use at most this share of the source tokens
_COMPLETE_SENTENCES = re.compile(r"^.*[.!?][\"')\]]*(?=\s|$)", re.DOTALL)


def _tidy(summary: str) -> str:
    """Drop an unfinished final sentence and capitalise the first letter."""
    summary = re.sub(r"\s+([.,!?])", r"\1", " ".join(summary.split()))
    if complete := _COMPLETE_SENTENCES.match(summary):
        summary = complete.group()
    return summary[:1].upper() + summary[1:]


class Summarizer:
    def __init__(self, model: LazyModel[SummaryModel], settings: Settings) -> None:
        self._model = model
        self._settings = settings

    def summarize(self, source: ValidatedText) -> SummaryResult:
        """Condense ``source`` into a short summary.

        Pre: ``source`` was produced by TextValidator and has at least
            ``settings.min_summary_words`` words.
        Post: the summary is not blank and was generated within
            ``settings.max_summary_tokens``.
        Raises: InvalidInputError, ModelLoadError, InferenceError.
        """
        minimum = self._settings.min_summary_words
        if source.word_count < minimum:
            raise InvalidInputError(
                f"Summaries need at least {minimum} words; this text has {source.word_count}.",
                code="too_short_to_summarize",
            )
        model = self._model.get()
        return run_inference(lambda: self._summarize(model, source))

    def _summarize(self, model: SummaryModel, source: ValidatedText) -> SummaryResult:
        tokens = require_token_limit(model, source.text)
        shortest = self._settings.min_summary_tokens
        longest = min(
            self._settings.max_summary_tokens, max(shortest + 1, int(tokens * _LENGTH_RATIO))
        )
        assert 0 < shortest < longest <= self._settings.max_summary_tokens
        summary = model.generate(source.text, min_tokens=shortest, max_tokens=longest)
        return SummaryResult(_tidy(summary), source.word_count)
