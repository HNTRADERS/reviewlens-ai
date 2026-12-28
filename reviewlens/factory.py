"""Wires the real Hugging Face models into the services."""

from .analyzer import ReviewAnalyzer
from .classification import TopicClassifier
from .config import Settings
from .models import HFSentimentModel, HFSummaryModel, HFTopicModel, LazyModel
from .sentiment import SentimentAnalyzer
from .summarization import Summarizer
from .validation import TextValidator


def create_analyzer(settings: Settings | None = None, *, preload: bool = False) -> ReviewAnalyzer:
    """Build an analyzer. Create one per process and share it between requests.

    With ``preload`` the models are loaded now instead of on first use.
    Raises: ModelLoadError, only when ``preload`` is true.
    """
    settings = settings or Settings()
    device = settings.device
    sentiment = LazyModel("sentiment", lambda: HFSentimentModel(settings.sentiment_model, device))
    summary = LazyModel("summary", lambda: HFSummaryModel(settings.summary_model, device))
    topic = LazyModel("topic", lambda: HFTopicModel(settings.topic_model, device))
    if preload:
        for model in (sentiment, summary, topic):
            model.get()
    return ReviewAnalyzer(
        TextValidator(settings),
        SentimentAnalyzer(sentiment, settings),
        Summarizer(summary, settings),
        TopicClassifier(topic, settings),
    )
