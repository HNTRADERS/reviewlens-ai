"""ReviewLens AI core engine: UI-independent analysis of written feedback.

Importing this package is cheap: torch and transformers are only imported when
a model is first loaded.
"""

from .analyzer import ReviewAnalyzer
from .config import Settings
from .exceptions import (
    ConfigurationError,
    InferenceError,
    InvalidInputError,
    ModelLoadError,
    ReviewLensError,
    UnsupportedLanguageError,
)
from .factory import create_analyzer
from .schemas import AnalysisReport, ClassificationResult, SentimentResult, SummaryResult

__all__ = [
    "AnalysisReport",
    "ClassificationResult",
    "ConfigurationError",
    "InferenceError",
    "InvalidInputError",
    "ModelLoadError",
    "ReviewAnalyzer",
    "ReviewLensError",
    "SentimentResult",
    "Settings",
    "SummaryResult",
    "UnsupportedLanguageError",
    "create_analyzer",
]
