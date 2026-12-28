import pytest

from reviewlens.classification import TopicClassifier
from reviewlens.exceptions import ConfigurationError, InferenceError
from tests.fakes import FakeTopicModel, lazy


def test_topics_are_ranked_and_named_not_described(settings, validator):
    result = TopicClassifier(lazy(FakeTopicModel()), settings).classify(
        validator.validate("The wifi is slow")
    )
    assert result.topic == "General Feedback"
    assert {t.topic for t in result.ranked} == set(settings.topics)
    scores = [t.score for t in result.ranked]
    assert scores == sorted(scores, reverse=True)
    assert result.confidence == scores[0]
    assert not result.is_confident  # 6/21 is below the 0.6 threshold


def test_custom_topics_replace_the_defaults(settings, validator):
    result = TopicClassifier(lazy(FakeTopicModel()), settings).classify(
        validator.validate("The parcel was late"),
        {"Price": "cost", "Delivery": "shipping"},
    )
    assert [t.topic for t in result.ranked] == ["Delivery", "Price"]
    assert result.is_confident


@pytest.mark.parametrize(
    "topics",
    [
        {},
        {"Only": "one topic"},
        {"A": "first", "B": "  "},
        {"A": "first", "a ": "second"},
        {"A": "same", "B": "Same"},
        {"A": "first", "B": 3},
        ["A", "B"],
        {f"T{i}": f"topic {i}" for i in range(21)},
    ],
)
def test_invalid_topics_are_rejected_before_inference(settings, validator, topics):
    model = FakeTopicModel()
    with pytest.raises(ConfigurationError):
        TopicClassifier(lazy(model), settings).classify(validator.validate("Some text"), topics)
    assert model.calls == 0


def test_missing_topic_score_is_an_inference_error(settings, validator):
    model = FakeTopicModel()
    model.score = lambda text, candidates, template: {candidates[0]: 1.0}
    with pytest.raises(InferenceError):
        TopicClassifier(lazy(model), settings).classify(validator.validate("Some text"))
