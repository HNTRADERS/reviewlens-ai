import pytest

from reviewlens.config import Settings
from reviewlens.exceptions import InvalidInputError, UnsupportedLanguageError
from reviewlens.validation import TextValidator


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("", "empty_text"),
        (" \n\t ", "empty_text"),
        (None, "invalid_type"),
        (42, "invalid_type"),
        (["good"], "invalid_type"),
        ("ok", "text_too_short"),
        ("12345 !!!", "no_words"),
        ("a" * 2001, "text_too_long"),
    ],
)
def test_invalid_input_is_rejected_with_a_specific_code(validator, value, code):
    with pytest.raises(InvalidInputError) as caught:
        validator.validate(value)
    assert caught.value.code == code


def test_text_at_the_exact_limits_is_accepted(validator):
    assert validator.validate("a" * 2000).char_count == 2000
    assert validator.validate("bad").char_count == 3


def test_whitespace_and_control_characters_are_cleaned(validator):
    result = validator.validate("  Good\x00   food.\r\n\r\n  Bad \t service.  ")
    assert result.text == "Good food.\nBad service."
    assert result.word_count == 4


@pytest.mark.parametrize(
    "text",
    [
        "یہ یونیورسٹی بہت اچھی ہے",
        "很好的大学",
        "Le service était très mauvais et lent.",
        "El servicio fue muy malo y lento",
    ],
)
def test_unsupported_languages_are_rejected(text):
    with pytest.raises(UnsupportedLanguageError, match="Only English"):
        TextValidator(Settings()).validate(text)


def test_short_english_is_not_rejected_by_unreliable_detection():
    # langdetect reports "Very good" as Afrikaans with full confidence.
    assert TextValidator(Settings()).validate("Very good").language == "und"


def test_low_english_probability_is_rejected(settings):
    validator = TextValidator(settings, detector=lambda text: {"so": 0.57, "en": 0.43})
    with pytest.raises(UnsupportedLanguageError):
        validator.validate("five latin words go here")
