"""Input validation: the single gate that all user text passes through.

Known limitation: Roman Urdu (Urdu in Latin letters) is often detected as
English, so it is NOT reliably rejected and its results are not meaningful.
"""

import re
import unicodedata
from collections.abc import Callable, Mapping
from threading import Lock

from .config import Settings
from .exceptions import InvalidInputError, UnsupportedLanguageError
from .schemas import ValidatedText

LanguageDetector = Callable[[str], Mapping[str, float]]
"""Maps text to {language code: probability}. An empty mapping means unknown."""

ENGLISH = "en"
UNDETERMINED = "und"

_detector_lock = Lock()


def detect_languages(text: str) -> dict[str, float]:
    """Return language probabilities for ``text`` using langdetect."""
    from langdetect import DetectorFactory, LangDetectException, detect_langs

    # langdetect samples randomly and initialises its profiles lazily without locking.
    with _detector_lock:
        DetectorFactory.seed = 0
        try:
            return {guess.lang: guess.prob for guess in detect_langs(text)}
        except LangDetectException:
            return {}


def _clean(text: str) -> str:
    """Normalise Unicode, drop control characters and tidy whitespace."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in {"Cc", "Cs"})
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r" ?\n[ \n]*", "\n", text).strip()


def _is_mostly_latin(letters: list[str]) -> bool:
    latin = sum("LATIN" in unicodedata.name(c, "") for c in letters)
    return latin * 2 > len(letters)


class TextValidator:
    def __init__(self, settings: Settings, detector: LanguageDetector = detect_languages) -> None:
        self._settings = settings
        self._detect = detector

    def validate(self, text: object) -> ValidatedText:
        """Clean ``text`` and check that it can be analysed.

        Pre: none; any object is accepted and checked.
        Post: the returned text is clean, contains letters, is within the
            character limits, and is English or too short to determine.
        Raises: InvalidInputError, UnsupportedLanguageError.
        """
        if not isinstance(text, str):
            raise InvalidInputError("Please provide the feedback as text.", code="invalid_type")

        limits = self._settings
        cleaned = _clean(text)
        if not cleaned:
            raise InvalidInputError("Please enter some feedback to analyze.", code="empty_text")
        if len(cleaned) > limits.max_chars:
            raise InvalidInputError(
                f"This text has {len(cleaned):,} characters. "
                f"The limit is {limits.max_chars:,}; please shorten it.",
                code="text_too_long",
            )
        if len(cleaned) < limits.min_chars:
            raise InvalidInputError(
                f"Please enter at least {limits.min_chars} characters.", code="text_too_short"
            )
        letters = [c for c in cleaned if c.isalpha()]
        if not letters:
            raise InvalidInputError("Please enter feedback that contains words.", code="no_words")

        word_count = len(cleaned.split())
        language = self._check_language(cleaned, letters, word_count)

        assert limits.min_chars <= len(cleaned) <= limits.max_chars
        return ValidatedText(cleaned, word_count, language)

    def _check_language(self, text: str, letters: list[str], word_count: int) -> str:
        unsupported = UnsupportedLanguageError(
            "This text does not appear to be in English. Only English is supported."
        )
        if not _is_mostly_latin(letters):
            raise unsupported
        if word_count < self._settings.min_words_for_language_check:
            return UNDETERMINED
        probabilities = self._detect(text)
        if not probabilities:
            return UNDETERMINED
        if probabilities.get(ENGLISH, 0.0) < self._settings.min_english_probability:
            raise unsupported
        return ENGLISH
