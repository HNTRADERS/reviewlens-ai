import pytest

from reviewlens.exceptions import InferenceError, InvalidInputError
from reviewlens.summarization import Summarizer
from tests.fakes import LONG_TEXT, FakeSummaryModel, lazy


def test_summary_is_returned_within_the_configured_limits(settings, validator):
    model = FakeSummaryModel()
    source = validator.validate(LONG_TEXT)
    result = Summarizer(lazy(model), settings).summarize(source)
    assert result.summary == "Lectures are clear. the portal crashes."
    assert result.source_word_count == source.word_count
    shortest, longest = model.limits
    assert shortest == settings.min_summary_tokens
    assert shortest < longest <= settings.max_summary_tokens
    assert longest < source.word_count


def test_minimum_word_count_boundary(settings, validator):
    model = FakeSummaryModel()
    summarizer = Summarizer(lazy(model), settings)
    with pytest.raises(InvalidInputError) as caught:
        summarizer.summarize(validator.validate("word " * 39))
    assert caught.value.code == "too_short_to_summarize"
    assert model.calls == 0
    assert summarizer.summarize(validator.validate("word " * 40)).summary


@pytest.mark.parametrize("output", ["", "   \n"])
def test_blank_model_output_is_an_inference_error(settings, validator, output):
    with pytest.raises(InferenceError):
        Summarizer(lazy(FakeSummaryModel(output)), settings).summarize(
            validator.validate(LONG_TEXT)
        )


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Fees rose 3.5 percent . The portal cras", "Fees rose 3.5 percent."),
        ("no full stop at all", "No full stop at all"),
        ('she said "it works." then the', 'She said "it works."'),
    ],
)
def test_unfinished_final_sentence_is_dropped(settings, validator, output, expected):
    summarizer = Summarizer(lazy(FakeSummaryModel(output)), settings)
    assert summarizer.summarize(validator.validate(LONG_TEXT)).summary == expected
