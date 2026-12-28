"""Fixtures shared by the unit and UI suites."""

import socket

import pytest

from reviewlens.analyzer import ReviewAnalyzer
from reviewlens.classification import TopicClassifier
from reviewlens.config import Settings
from reviewlens.sentiment import SentimentAnalyzer
from reviewlens.summarization import Summarizer
from reviewlens.validation import TextValidator

from .fakes import FakeSentimentModel, FakeSummaryModel, FakeTopicModel, lazy


@pytest.fixture(autouse=True)
def no_network(request, monkeypatch):
    """Only integration tests may use the network."""
    if request.node.get_closest_marker("integration"):
        return

    def refuse(*args, **kwargs):
        raise AssertionError("unit tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def validator(settings):
    return TextValidator(settings, detector=lambda text: {"en": 1.0})


@pytest.fixture
def build(settings, validator):
    """Build an analyzer, replacing any of the three fake models."""

    def _build(sentiment=None, summary=None, topic=None):
        return ReviewAnalyzer(
            validator,
            SentimentAnalyzer(sentiment or lazy(FakeSentimentModel()), settings),
            Summarizer(summary or lazy(FakeSummaryModel()), settings),
            TopicClassifier(topic or lazy(FakeTopicModel()), settings),
        )

    return _build
