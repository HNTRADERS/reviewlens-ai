"""Model interfaces, lazy loading, and the Hugging Face implementations.

Services depend only on the Protocols below, so tests can inject light fakes.
"""

import logging
import time
from collections.abc import Callable, Sequence
from threading import Lock
from typing import Any, Protocol

from .config import ModelSpec
from .exceptions import InferenceError, InvalidInputError, ModelLoadError, ReviewLensError

logger = logging.getLogger(__name__)


class TextModel(Protocol):
    max_input_tokens: int

    def count_tokens(self, text: str) -> int: ...


class SentimentModel(TextModel, Protocol):
    def predict(self, texts: Sequence[str]) -> list[dict[str, float]]:
        """Return {label: probability} for each text, in order."""
        ...


class TopicModel(TextModel, Protocol):
    def score(self, text: str, candidates: Sequence[str], template: str) -> dict[str, float]:
        """Return {candidate: probability} covering every candidate."""
        ...


class SummaryModel(TextModel, Protocol):
    def generate(self, text: str, *, min_tokens: int, max_tokens: int) -> str: ...


class LazyModel[T]:
    """Loads a model on first use and then reuses it.

    Invariant: ``loader`` succeeds at most once, even with concurrent callers.
    A failed load is not cached, so a later request can retry.
    """

    def __init__(self, name: str, loader: Callable[[], T]) -> None:
        self._name = name
        self._loader = loader
        self._lock = Lock()
        self._model: T | None = None

    def get(self) -> T:
        """Return the model. Raises: ModelLoadError."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load()
        return self._model

    def _load(self) -> T:
        started = time.perf_counter()
        try:
            model = self._loader()
        except Exception as error:
            raise ModelLoadError(
                "This AI model is currently unavailable. Please try again shortly.",
                detail=f"{self._name}: {type(error).__name__}: {error}",
            ) from error
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        logger.info("model_loaded", extra={"model": self._name, "duration_ms": elapsed_ms})
        return model


def run_inference[R](operation: Callable[[], R]) -> R:
    """Run ``operation``, converting unexpected failures to InferenceError."""
    try:
        return operation()
    except ReviewLensError:
        raise
    except Exception as error:
        # The original message may quote user text, so only its type is kept.
        raise InferenceError(
            "The AI model could not process this text. Please try again.",
            detail=type(error).__name__,
        ) from error


def require_token_limit(model: TextModel, text: str) -> int:
    """Return the token count, refusing text the model would silently truncate."""
    tokens = model.count_tokens(text)
    if tokens > model.max_input_tokens:
        raise InvalidInputError(
            "This text is too long for the AI model. Please shorten it.", code="text_too_long"
        )
    return tokens


def _resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class _HuggingFaceModel:
    """Shared tokenizer handling. Inference is serialised per model because fast
    tokenizers are not safe to use from several threads at once."""

    max_input_tokens = 512

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._lock = Lock()

    def count_tokens(self, text: str) -> int:
        with self._lock:
            return len(self._tokenizer(text, truncation=False, verbose=False).input_ids)


class HFSentimentModel(_HuggingFaceModel):
    _BATCH_SIZE = 16

    def __init__(self, spec: ModelSpec, device: str) -> None:
        from transformers import pipeline

        self._pipeline = pipeline(
            "text-classification",
            model=spec.repo_id,
            revision=spec.revision,
            device=_resolve_device(device),
            top_k=None,
        )
        super().__init__(self._pipeline.tokenizer)

    @staticmethod
    def _mask(text: str) -> str:
        """Replace handles and links with the placeholders used in training."""

        def mask_word(word: str) -> str:
            if word.startswith("@") and len(word) > 1:
                return "@user"
            return "http" if word.startswith(("http://", "https://")) else word

        return " ".join(map(mask_word, text.split()))

    def predict(self, texts: Sequence[str]) -> list[dict[str, float]]:
        with self._lock:
            outputs = self._pipeline([self._mask(t) for t in texts], batch_size=self._BATCH_SIZE)
        return [{item["label"].lower(): float(item["score"]) for item in out} for out in outputs]


class HFTopicModel(_HuggingFaceModel):
    # The hypothesis shares the 512-token window with the text.
    max_input_tokens = 512 - 48

    def __init__(self, spec: ModelSpec, device: str) -> None:
        import torch
        from transformers import pipeline

        self._pipeline = pipeline(
            "zero-shot-classification",
            model=spec.repo_id,
            revision=spec.revision,
            device=_resolve_device(device),
            dtype=torch.float32,  # stored as float16, which is slow on CPU
        )
        super().__init__(self._pipeline.tokenizer)

    def score(self, text: str, candidates: Sequence[str], template: str) -> dict[str, float]:
        with self._lock:
            output = self._pipeline(text, list(candidates), hypothesis_template=template)
        return dict(zip(output["labels"], map(float, output["scores"]), strict=True))


class HFSummaryModel(_HuggingFaceModel):
    # Transformers 5 removed the "summarization" pipeline, so generate directly.
    _PREFIX = "summarize: "

    def __init__(self, spec: ModelSpec, device: str) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        super().__init__(AutoTokenizer.from_pretrained(spec.repo_id, revision=spec.revision))
        model = AutoModelForSeq2SeqLM.from_pretrained(spec.repo_id, revision=spec.revision)
        self._model = model.to(_resolve_device(device)).eval()

    def count_tokens(self, text: str) -> int:
        return super().count_tokens(self._PREFIX + text)

    def generate(self, text: str, *, min_tokens: int, max_tokens: int) -> str:
        import torch

        with self._lock, torch.inference_mode():
            inputs = self._tokenizer(self._PREFIX + text, return_tensors="pt")
            output = self._model.generate(
                **inputs.to(self._model.device),
                min_new_tokens=min_tokens,
                max_new_tokens=max_tokens,
                num_beams=4,
                do_sample=False,
                no_repeat_ngram_size=3,
            )
            return self._tokenizer.decode(output[0], skip_special_tokens=True)
