"""Immutable configuration. Invalid values are rejected at construction."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .exceptions import ConfigurationError

MAX_TOPICS = 20

# Display name -> phrase given to the zero-shot model. Descriptive phrases scored
# 12/12 against 11/12 for the bare names in the model-selection check.
DEFAULT_TOPICS: Mapping[str, str] = MappingProxyType(
    {
        "Academics": "teaching, courses, lectures or exams",
        "Administration": "administration, registration, fees or paperwork",
        "Facilities": "buildings, classrooms, cafeteria or other physical facilities",
        "Customer Service": "customer service or support staff",
        "Technology": "software, websites, apps, internet or devices",
        "General Feedback": "a general opinion",
    }
)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """A Hugging Face model pinned to an exact commit for reproducibility."""

    repo_id: str
    revision: str


def validate_topics(topics: Mapping[str, str]) -> dict[str, str]:
    """Return a cleaned copy of ``topics``.

    Pre: 2 to MAX_TOPICS entries; names and descriptions are non-blank strings
        and unique ignoring case.
    Post: names and descriptions are stripped; order is preserved.
    Raises: ConfigurationError.
    """
    if not isinstance(topics, Mapping):
        raise ConfigurationError("Topics must map each topic name to a description.")
    if not 2 <= len(topics) <= MAX_TOPICS:
        raise ConfigurationError(f"Provide between 2 and {MAX_TOPICS} topics.")
    if not all(isinstance(v, str) and v.strip() for item in topics.items() for v in item):
        raise ConfigurationError("Topic names and descriptions must be non-empty text.")

    cleaned = {name.strip(): description.strip() for name, description in topics.items()}
    for values in (topics.keys(), topics.values()):
        if len({value.strip().casefold() for value in values}) != len(topics):
            raise ConfigurationError("Topic names and descriptions must be unique.")
    return cleaned


@dataclass(frozen=True, slots=True)
class Settings:
    """All tunable limits and thresholds.

    Invariant: every instance satisfies the checks in ``__post_init__``.
    """

    sentiment_model: ModelSpec = ModelSpec(
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7",
    )
    topic_model: ModelSpec = ModelSpec(
        "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
        "262ae02f29173eec1c250f90804dc7edc677dcff",
    )
    summary_model: ModelSpec = ModelSpec(
        "Falconsai/text_summarization",
        "6e505f907968c4a9360773ff57885cdc6dca4bfd",
    )
    device: str = "auto"  # "auto", "cpu" or "cuda"

    min_chars: int = 3
    max_chars: int = 2000

    # Below this many words language detection is unreliable ("Very good" is
    # reported as Afrikaans), so only the writing system is checked.
    min_words_for_language_check: int = 5
    min_english_probability: float = 0.5

    # A review is mixed when it has both a positive and a negative segment, each
    # at least this confident.
    mixed_segment_confidence: float = 0.6

    min_summary_words: int = 40
    min_summary_tokens: int = 15
    max_summary_tokens: int = 130

    topics: Mapping[str, str] = field(default_factory=lambda: DEFAULT_TOPICS)
    hypothesis_template: str = "This feedback is about {}."
    # In a 15-review check, wrong topics scored about 0.5 and nearly all correct
    # ones above 0.7. Results below this are reported as not confident.
    min_topic_confidence: float = 0.6

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ConfigurationError("Device must be 'auto', 'cpu' or 'cuda'.")
        if not 1 <= self.min_chars < self.max_chars:
            raise ConfigurationError("Character limits must satisfy 1 <= minimum < maximum.")
        if not 0 < self.min_summary_tokens < self.max_summary_tokens:
            raise ConfigurationError("Summary limits must satisfy 0 < minimum < maximum.")
        if self.min_words_for_language_check < 1 or self.min_summary_words < 1:
            raise ConfigurationError("Word limits must be at least 1.")
        for value in (
            self.min_english_probability,
            self.mixed_segment_confidence,
            self.min_topic_confidence,
        ):
            if not 0 <= value <= 1:
                raise ConfigurationError("Thresholds must be between 0 and 1.")
        if self.hypothesis_template.count("{}") != 1:
            raise ConfigurationError("The hypothesis template needs exactly one '{}'.")
        object.__setattr__(self, "topics", MappingProxyType(validate_topics(self.topics)))
