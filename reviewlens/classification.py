"""Zero-shot topic classification."""

from collections.abc import Mapping

from .config import Settings, validate_topics
from .models import LazyModel, TopicModel, require_token_limit, run_inference
from .schemas import ClassificationResult, TopicScore, ValidatedText


class TopicClassifier:
    def __init__(self, model: LazyModel[TopicModel], settings: Settings) -> None:
        self._model = model
        self._settings = settings

    def classify(
        self, source: ValidatedText, topics: Mapping[str, str] | None = None
    ) -> ClassificationResult:
        """Rank ``topics`` (default: the configured ones) by relevance.

        Pre: ``source`` was produced by TextValidator; ``topics`` maps names to
            descriptions and satisfies ``validate_topics``.
        Post: every topic appears once, in descending score order; scores sum to 1.
        Raises: ConfigurationError, InvalidInputError, ModelLoadError, InferenceError.
        """
        chosen = self._settings.topics if topics is None else validate_topics(topics)
        model = self._model.get()
        return run_inference(lambda: self._classify(model, source.text, chosen))

    def _classify(
        self, model: TopicModel, text: str, topics: Mapping[str, str]
    ) -> ClassificationResult:
        require_token_limit(model, text)
        scores = model.score(text, list(topics.values()), self._settings.hypothesis_template)
        ranked = sorted(
            (TopicScore(name, scores[description]) for name, description in topics.items()),
            key=lambda item: item.score,
            reverse=True,
        )
        return ClassificationResult(
            ranked=tuple(ranked),
            is_confident=ranked[0].score >= self._settings.min_topic_confidence,
        )
