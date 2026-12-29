"""Checks the ZeroGPU adapter against a stand-in for the ``spaces`` package."""

import importlib
import pickle
import sys
from types import ModuleType, SimpleNamespace

import pytest

from reviewlens.exceptions import InvalidInputError, ModelLoadError
from tests.fakes import LONG_TEXT
from ui.engine import AnalysisEngine, EngineState


class ClientError(Exception):
    pass


class QuotaExceeded(ClientError):
    pass


class TaskAborted(Exception):
    pass


class TaskFailed(Exception):
    """Like ZeroGPUTaskException: wraps whatever went wrong in the GPU process."""

    def __init__(self, exception):
        super().__init__(type(exception).__name__)
        self.exception = exception


@pytest.fixture
def gpu(monkeypatch, build):
    """The adapter module with fake models; ``gpu.calls`` counts GPU requests."""
    state = SimpleNamespace(calls=0, error=None, created=[])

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
    fake.zero = SimpleNamespace(
        ZeroGPUClientError=ClientError,
        ZeroGPUTaskAborted=TaskAborted,
        ZeroGPUTaskException=TaskFailed,
    )
    monkeypatch.setitem(sys.modules, "spaces", fake)
    monkeypatch.delitem(sys.modules, "ui.zerogpu", raising=False)
    module = importlib.import_module("ui.zerogpu")

    def create(settings, *, preload=False):
        state.created.append((settings.device, preload))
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
    assert gpu.created == [("cuda", True), ("cpu", False)]


def test_invalid_input_never_uses_gpu_time(gpu):
    with pytest.raises(InvalidInputError):
        gpu.module.ZeroGPUAnalyzer().analyze("  ")
    assert gpu.calls == 0


@pytest.mark.parametrize("error", [QuotaExceeded("0s left"), ClientError(), TaskAborted()])
def test_cpu_takes_over_when_no_gpu_is_available(gpu, caplog, error):
    gpu.error = error
    with caplog.at_level("WARNING", logger="reviewlens.ui"):
        assert gpu.module.ZeroGPUAnalyzer().analyze(LONG_TEXT).is_complete
    assert gpu.calls == 1
    assert [record.message for record in caplog.records] == ["gpu_refused"]


def test_cpu_takes_over_when_the_gpu_is_broken(gpu, caplog):
    gpu.error = TaskFailed(RuntimeError("No CUDA GPUs are available"))
    with caplog.at_level("ERROR", logger="reviewlens.ui"):
        assert gpu.module.ZeroGPUAnalyzer().analyze(LONG_TEXT).is_complete
    assert gpu.calls == 1
    assert [(r.message, r.detail) for r in caplog.records] == [("gpu_failed", "RuntimeError")]


def test_unrelated_errors_are_not_hidden_by_the_fallback(gpu):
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
    assert attempts == [True, False, False]
