"""Runs the analyzer on Hugging Face ZeroGPU.

Import this module only on a ZeroGPU Space: ``spaces`` is not needed elsewhere, and
it must be imported before torch. ZeroGPU runs each decorated call in a separate
process that holds a GPU only for that call, so the models are placed on ``cuda``
once, at startup, and every call reuses them.
"""

import logging

import spaces

from reviewlens import AnalysisReport, ModelLoadError, Settings, create_analyzer
from reviewlens.validation import TextValidator

from .engine import CapacityError

logger = logging.getLogger("reviewlens.ui")

# Seconds reserved per analysis. Visitors need this much daily quota left to start,
# so it is kept well under the 60-second default.
GPU_SECONDS = 30


class ZeroGPUAnalyzer:
    """Has the same ``analyze`` contract as ReviewAnalyzer, plus CapacityError."""

    def __init__(self) -> None:
        settings = Settings(device="cuda")
        self._validator = TextValidator(settings)
        try:
            analyzer = create_analyzer(settings, preload=True)
        except ModelLoadError as error:
            # Start anyway: the page then reports which techniques are unavailable.
            logger.error("preload_failed", extra={"code": error.code, "detail": error.detail})
            analyzer = create_analyzer(settings)

        def analyze_on_gpu(text: str) -> AnalysisReport:
            return analyzer.analyze(text)

        self._analyze_on_gpu = spaces.GPU(analyze_on_gpu, duration=GPU_SECONDS)

    def analyze(self, text: object) -> AnalysisReport:
        """Raises: InvalidInputError, before any GPU time is used; CapacityError."""
        source = self._validator.validate(text)
        try:
            return self._analyze_on_gpu(source.text)
        except spaces.zero.ZeroGPUQuotaExceeded as error:
            raise CapacityError(
                "Your free GPU time for today is used up. Sign in to Hugging Face for a "
                "larger daily allowance, or come back tomorrow."
            ) from error
        except spaces.zero.ZeroGPUClientError as error:
            raise CapacityError(
                "The shared GPUs are busy. Wait a moment, then select Analyze again."
            ) from error
