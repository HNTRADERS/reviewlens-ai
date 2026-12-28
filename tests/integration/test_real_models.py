"""Runs the real pinned models. Downloads about 900 MB on first use.

pytest -m integration
"""

from concurrent.futures import ThreadPoolExecutor

import pytest

from reviewlens import create_analyzer
from reviewlens.schemas import Sentiment, Stage

pytestmark = pytest.mark.integration

REVIEW = (
    "I have been a student in the software engineering department for two years. The professors "
    "are knowledgeable and explain difficult concepts with practical examples. However, the "
    "registration system crashes every semester, and it took the administration office three "
    "weeks to correct an error in my enrollment. The library is quiet and well stocked, although "
    "it closes at six in the evening, which is too early for students with late classes."
)


@pytest.fixture(scope="module")
def analyzer():
    return create_analyzer(preload=True)


def test_full_analysis_of_a_long_review(analyzer):
    report = analyzer.analyze(REVIEW)
    assert report.is_complete, report.errors
    assert report.sentiment.is_mixed
    assert report.summary.word_count < report.source.word_count
    assert report.summary.summary.endswith((".", "!", "?"))
    assert len(report.classification.ranked) == 6


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The lectures were excellent and the staff were very helpful.", Sentiment.POSITIVE),
        ("Terrible service, I waited two hours and nobody helped.", Sentiment.NEGATIVE),
        ("The office is open from nine to five on weekdays.", Sentiment.NEUTRAL),
    ],
)
def test_clear_sentiment(analyzer, text, expected):
    result = analyzer.analyze(text).sentiment
    assert result.label is expected
    assert not result.is_mixed


def test_mixed_sentence_is_flagged(analyzer):
    report = analyzer.analyze("The teaching is brilliant but the labs are falling apart.")
    assert report.sentiment.is_mixed


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The professor explains algorithms clearly in every lecture.", "Academics"),
        ("The registrar took three weeks to process my enrollment form.", "Administration"),
        ("The library air conditioning is broken and the washrooms are dirty.", "Facilities"),
        ("The support agent was rude when I asked for help with my order.", "Customer Service"),
        ("The mobile app crashes every time I log in.", "Technology"),
    ],
)
def test_clear_topics(analyzer, text, expected):
    assert analyzer.analyze(text).classification.topic == expected


def test_custom_topics(analyzer):
    topics = {"Delivery": "delivery and shipping", "Price": "price and cost"}
    report = analyzer.analyze("The parcel arrived two weeks late and was damaged.", topics)
    assert report.classification.topic == "Delivery"


def test_longest_accepted_text_is_processed(analyzer):
    text = (REVIEW + " ") * 6
    report = analyzer.analyze(text[:2000])
    assert report.is_complete, report.errors


def test_token_dense_text_is_refused_not_truncated(analyzer):
    report = analyzer.analyze("Good food " + "🙂🎉 " * 600)
    assert report.errors[Stage.SENTIMENT].code == "text_too_long"


def test_concurrent_requests(analyzer):
    with ThreadPoolExecutor(3) as pool:
        reports = list(pool.map(analyzer.analyze, [REVIEW] * 3))
    assert all(r.is_complete for r in reports)
    assert len({r.summary.summary for r in reports}) == 1
