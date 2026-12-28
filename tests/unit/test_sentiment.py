import pytest

from reviewlens.exceptions import InferenceError, InvalidInputError
from reviewlens.schemas import Sentiment, SentimentResult
from reviewlens.sentiment import SentimentAnalyzer, split_segments
from tests.fakes import FakeSentimentModel, lazy


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The food was good", Sentiment.POSITIVE),
        ("The food was bad", Sentiment.NEGATIVE),
        ("The food was served", Sentiment.NEUTRAL),
    ],
)
def test_each_sentiment_outcome(settings, validator, text, expected):
    analyzer = SentimentAnalyzer(lazy(FakeSentimentModel()), settings)
    result = analyzer.analyze(validator.validate(text))
    assert result.label is expected
    assert result.confidence == max(result.scores.values())
    assert sum(result.scores.values()) == pytest.approx(1)
    assert not result.is_mixed


def test_conflicting_segments_are_flagged_as_mixed(settings, validator):
    analyzer = SentimentAnalyzer(lazy(FakeSentimentModel()), settings)
    result = analyzer.analyze(validator.validate("Teaching is good but the labs are bad"))
    assert result.is_mixed
    assert [s.label for s in result.segments] == [Sentiment.POSITIVE, Sentiment.NEGATIVE]


def test_same_direction_segments_are_not_mixed(settings, validator):
    analyzer = SentimentAnalyzer(lazy(FakeSentimentModel()), settings)
    assert not analyzer.analyze(validator.validate("Labs are good. Food is good.")).is_mixed


def test_segments_are_not_batched_with_the_full_text(settings, validator):
    # Sharing a batch pads every segment to full length and is far slower.
    batches = []
    model = FakeSentimentModel()
    predict = model.predict
    model.predict = lambda texts: batches.append(list(texts)) or predict(texts)
    text = "Food is good. Labs are bad."
    SentimentAnalyzer(lazy(model), settings).analyze(validator.validate(text))
    assert batches == [[text], ["Food is good.", "Labs are bad."]]


def test_segment_splitting():
    text = "Great staff, but slow wifi. Yes! The butter was fresh; prices rose"
    assert split_segments(text) == [
        "Great staff",
        "but slow wifi.",
        "The butter was fresh",
        "prices rose",
    ]


@pytest.mark.parametrize(
    "overall",
    [
        {"positive": 1.4, "neutral": -0.4, "negative": 0.0},
        {"positive": float("nan"), "neutral": 0.5, "negative": 0.5},
        {"positive": 0.5, "neutral": 0.1, "negative": 0.1},
        {"positive": 0.5, "negative": 0.5},
        {"LABEL_0": 1.0},
    ],
)
def test_malformed_model_scores_become_inference_errors(settings, validator, overall):
    analyzer = SentimentAnalyzer(lazy(FakeSentimentModel(overall)), settings)
    with pytest.raises(InferenceError):
        analyzer.analyze(validator.validate("The food was good"))


def test_confidence_boundaries_zero_and_one_are_valid():
    scores = {Sentiment.POSITIVE: 1.0, Sentiment.NEUTRAL: 0.0, Sentiment.NEGATIVE: 0.0}
    assert SentimentResult(Sentiment.POSITIVE, scores).confidence == 1.0


def test_text_beyond_the_token_window_is_rejected_not_truncated(settings, validator):
    model = FakeSentimentModel()
    model.max_input_tokens = 3
    with pytest.raises(InvalidInputError) as caught:
        SentimentAnalyzer(lazy(model), settings).analyze(validator.validate("one two three four"))
    assert caught.value.code == "text_too_long"
    assert model.calls == 0
