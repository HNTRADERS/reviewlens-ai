import re
from html import unescape

import pytest

from reviewlens.schemas import (
    AnalysisReport,
    ClassificationResult,
    SegmentSentiment,
    Sentiment,
    SentimentResult,
    Stage,
    StageError,
    SummaryResult,
    TopicScore,
    ValidatedText,
)
from ui import render
from ui.engine import EngineState

ATTACK = '<img src=x onerror=alert(1)> & "quotes" ${1+1}'
SCORES = {Sentiment.POSITIVE: 0.1, Sentiment.NEUTRAL: 0.2, Sentiment.NEGATIVE: 0.7}


def visible_text(html):
    """Text a sighted reader sees: no tags, symbols or screen-reader notes."""
    html = re.sub(r'<span class="rl-(symbol|sr)".*?</span>', "", html)
    return unescape(re.sub(r"<[^>]+>", "", html))


def make_report(text="Fine labs.", errors=None, mixed=False, confident=True, summary="A summary."):
    errors = errors or {}
    results = {
        Stage.SENTIMENT: SentimentResult(Sentiment.NEGATIVE, SCORES, is_mixed=mixed),
        Stage.SUMMARY: SummaryResult(summary, 50),
        Stage.CLASSIFICATION: ClassificationResult(
            (TopicScore("Facilities", 0.7), TopicScore("Academics", 0.3)), confident
        ),
    }
    kept = {stage.value: result for stage, result in results.items() if stage not in errors}
    return AnalysisReport(
        source=ValidatedText(text, len(text.split()), "en"), errors=errors, **kept
    )


def test_all_three_results_are_shown():
    html = render.report(make_report())
    assert "Negative" in html and "70% confidence" in html
    assert "A summary." in html
    assert html.index("Facilities") < html.index("Academics")
    assert "Mixed opinions" not in html and "Low confidence" not in html


def test_warnings_follow_the_backend_flags():
    html = render.report(make_report(mixed=True, confident=False))
    assert "Mixed opinions" in html and "Low confidence" in html


@pytest.mark.parametrize("stage", list(Stage))
def test_one_failed_stage_leaves_the_others_visible(stage):
    error = StageError("inference_failed", "The model could not process this text.")
    html = render.report(make_report(errors={stage: error}))
    assert html.count("This result is unavailable") == 1
    evidence = {
        Stage.SENTIMENT: "rl-split",
        Stage.SUMMARY: "A summary.",
        Stage.CLASSIFICATION: "rl-topics",
    }
    for other, marker in evidence.items():
        assert (marker in html) is (other is not stage)


def test_short_text_is_explained_not_reported_as_a_failure():
    error = StageError("too_short_to_summarize", "Summaries need at least 40 words.")
    html = render.report(make_report(errors={Stage.SUMMARY: error}))
    assert "Summaries need at least 40 words." in html
    assert "rl-notice-error" not in html


def test_total_model_failure_shows_no_results():
    error = StageError("model_unavailable", "This AI model is currently unavailable.")
    html = render.report(make_report(errors=dict.fromkeys(Stage, error)))
    assert "No AI model could be loaded" in html
    assert "%" not in html


def test_user_and_model_text_is_escaped():
    html = render.report(make_report(text=ATTACK, summary=ATTACK)) + render.input_error(ATTACK)
    assert "<img" not in html
    assert html.count("&lt;img") == 3


def test_marked_text_is_complete_and_unchanged():
    text = "Yes! Labs are <old>.\nStaff are kind, but slow & rude. OK"
    segments = (
        SegmentSentiment("Labs are <old>.", Sentiment.NEGATIVE, 0.8),
        SegmentSentiment("Staff are kind", Sentiment.POSITIVE, 0.9),
        SegmentSentiment("but slow & rude.", Sentiment.NEGATIVE, 0.9),
        SegmentSentiment("not in the text", Sentiment.NEUTRAL, 0.9),
    )
    html = render.mark_segments(text, segments)
    assert visible_text(html) == text
    assert html.count("<mark") == 3


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0, "0%"), (0.004, "<1%"), (0.5, "50%"), (0.9, "90%"), (0.996, ">99%"), (1, "100%")],
)
def test_percentages_do_not_overstate_certainty(score, expected):
    assert render.percent(score) == expected


def test_every_engine_state_has_a_status():
    labels = {visible_text(render.status(state)) for state in EngineState}
    assert len(labels) == len(EngineState)


@pytest.mark.parametrize("state", [EngineState.LOADING, EngineState.READY])
def test_waiting_preview_escapes_and_shortens_the_text(state):
    html = render.loading(state, "<script>alert(1)</script> " + "word " * 400)

    assert "&lt;script&gt;" in html and "<script>" not in html
    assert len(html) < 1500


def test_waiting_state_without_text_has_no_preview():
    assert "rl-scan" not in render.loading(EngineState.READY, "   ")


def test_hero_example_is_hidden_from_screen_readers():
    html = render.opening()

    assert html.count("<h1>") == 1
    assert '<div class="rl-lens" aria-hidden="true">' in html
