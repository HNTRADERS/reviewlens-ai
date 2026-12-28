"""Checks the ZeroGPU adapter against a stand-in for the ``spaces`` package."""

import importlib
import pickle
import sys
from types import ModuleType, SimpleNamespace

import pytest

from reviewlens.exceptions import InvalidInputError, ModelLoadError
from tests.fakes import LONG_TEXT
from ui.engine import AnalysisEngine, EngineState
from ui.layout import build_app


class ClientError(Exception):
    pass


class QuotaExceeded(ClientError):
    pass


@pytest.fixture
def gpu(monkeypatch, build):
    """The adapter module with fake models; ``gpu.calls`` counts GPU requests."""
    state = SimpleNamespace(calls=0, error=None, preloads=[])

    def decorate(task, duration):
        def wrapper(text):
            state.calls += 1
            if state.error:
                raise state.error
            # Results cross a process boundary on ZeroGPU.
            return pickle.loads(pickle.dumps(task(text)))

        return wrapper

    fake = ModuleType("spaces")
    fake.GPU = decorate
    fake.zero = SimpleNamespace(ZeroGPUClientError=ClientError, ZeroGPUQuotaExceeded=QuotaExceeded)
    monkeypatch.setitem(sys.modules, "spaces", fake)
    monkeypatch.delitem(sys.modules, "ui.zerogpu", raising=False)
    module = importlib.import_module("ui.zerogpu")

    def create(settings, *, preload=False):
        assert settings.device == "cuda"
        state.preloads.append(preload)
        return build()

    monkeypatch.setattr(module, "create_analyzer", create)
    state.module = module
    yield state
    sys.modules.pop("ui.zerogpu", None)


def test_analysis_uses_one_gpu_call_and_models_are_preloaded_once(gpu):
    engine = AnalysisEngine(gpu.module.ZeroGPUAnalyzer, preloaded=True)
    assert engine.state is EngineState.READY
    assert engine.analyze(LONG_TEXT).is_complete
    assert engine.analyze(LONG_TEXT).is_complete
    assert gpu.calls == 2
    assert gpu.preloads == [True]


def test_invalid_input_never_uses_gpu_time(gpu):
    with pytest.raises(InvalidInputError):
        gpu.module.ZeroGPUAnalyzer().analyze("  ")
    assert gpu.calls == 0


@pytest.mark.parametrize(
    ("error", "expected"),
    [(QuotaExceeded("raw"), "used up"), (ClientError("raw"), "GPUs are busy")],
)
def test_gpu_limits_are_explained_on_the_page(gpu, error, expected):
    gpu.error = error
    app = build_app(AnalysisEngine(gpu.module.ZeroGPUAnalyzer, preloaded=True))
    run = next(event.fn for event in app.fns.values() if event.name == "run")
    _, results, status = run(LONG_TEXT)
    assert expected in results and "raw" not in results
    assert "AI analysis ready" in status  # the models themselves are fine


def test_unrelated_errors_are_not_reported_as_capacity(gpu):
    gpu.error = RuntimeError("bug")
    with pytest.raises(RuntimeError):
        gpu.module.ZeroGPUAnalyzer().analyze(LONG_TEXT)


def test_app_still_starts_when_preloading_fails(gpu, monkeypatch, build):
    attempts = []

    def create(settings, *, preload=False):
        attempts.append(preload)
        if preload:
            raise ModelLoadError("unavailable")
        return build()

    monkeypatch.setattr(gpu.module, "create_analyzer", create)
    assert gpu.module.ZeroGPUAnalyzer().analyze(LONG_TEXT).is_complete
    assert attempts == [True, False]
