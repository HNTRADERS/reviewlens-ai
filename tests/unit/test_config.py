import dataclasses

import pytest

from reviewlens.config import Settings
from reviewlens.exceptions import ConfigurationError


@pytest.mark.parametrize(
    "overrides",
    [
        {"device": "tpu"},
        {"min_chars": 0},
        {"min_chars": 10, "max_chars": 10},
        {"min_summary_tokens": 130},
        {"min_summary_words": 0},
        {"mixed_segment_confidence": 1.1},
        {"hypothesis_template": "no placeholder"},
        {"topics": {"Only": "one"}},
    ],
)
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ConfigurationError):
        Settings(**overrides)


def test_settings_cannot_be_modified():
    settings = Settings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.max_chars = 5
    with pytest.raises(TypeError):
        settings.topics["New"] = "topic"
