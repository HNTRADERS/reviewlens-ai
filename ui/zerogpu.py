"""Runs the analyzer on Hugging Face ZeroGPU, with the Space's CPU as a fallback.

Import this module only on a ZeroGPU Space: ``spaces`` is not needed elsewhere, and
it must be imported before torch. ZeroGPU runs each decorated call in a separate
process that holds a GPU only for that call, so the models are placed on ``cuda``
once, at startup, and every call reuses them.
"""

import logging

import spaces

from reviewlens import AnalysisReport, ModelLoadError, ReviewAnalyzer, Settings, create_analyzer
from reviewlens.validation import TextValidator

logger = logging.getLogger("reviewlens.ui")

# Seconds reserved per analysis; a typical one needs about two. Visitors must have
# this much daily quota left to start, so it is far below the 60-second default.
GPU_SECONDS = 15


class ZeroGPUAnalyzer:
    """Has the same ``analyze`` contract as ReviewAnalyzer."""

    def __init__(self) -> None:
        self._validator = TextValidator(Settings())
        gpu_analyzer = self._create_gpu_analyzer()
        # Its models load on first use, so they cost nothing unless a GPU is refused.
        self._cpu_analyzer = create_analyzer(Settings(device="cpu"))

        def analyze_on_gpu(text: str) -> AnalysisReport:
            return gpu_analyzer.analyze(text)

        self._analyze_on_gpu = spaces.GPU(analyze_on_gpu, duration=GPU_SECONDS)

    @staticmethod
    def _create_gpu_analyzer() -> ReviewAnalyzer:
        settings = Settings(device="cuda")
        try:
            return create_analyzer(settings, preload=True)
        except ModelLoadError as error:
            # Start anyway: the page then reports which techniques are unavailable.
            logger.error("preload_failed", extra={"code": error.code, "detail": error.detail})
            return create_analyzer(settings)

    def analyze(self, text: object) -> AnalysisReport:
        """Analyze on a GPU, or on the CPU when ZeroGPU has no working one to give.

        Raises: InvalidInputError, before any GPU time is used.
        """
        source = self._validator.validate(text)
        try:
            return self._analyze_on_gpu(source.text)
        except (spaces.zero.ZeroGPUClientError, spaces.zero.ZeroGPUTaskAborted) as error:
            # Quota used up, queue timeout, or the reserved time ran out.
            logger.warning("gpu_refused", extra={"detail": f"{type(error).__name__}: {error}"})
        except spaces.zero.ZeroGPUTaskException as error:
            # The GPU process failed, usually because its GPU did not start. A fault in
            # our own code would fail again on the CPU, so this does not hide it.
            logger.error("gpu_failed", extra={"detail": type(error.exception).__name__})
        return self._cpu_analyzer.analyze(source.text)
