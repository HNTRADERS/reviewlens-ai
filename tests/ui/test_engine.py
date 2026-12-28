from threading import Event

import pytest

from reviewlens.exceptions import InvalidInputError
from reviewlens.models import LazyModel
from tests.fakes import FakeSentimentModel, FakeSummaryModel, FakeTopicModel
from ui.engine import AnalysisEngine, EngineState


def fail():
    raise OSError("offline")


def start_and_wait(engine):
    engine.start().join(timeout=5)
    return engine.state


def test_warm_up_loads_each_model_exactly_once(build):
    loads, factories = [], []

    def counting(fake):
        return LazyModel(fake.__name__, lambda: loads.append(fake.__name__) or fake())

    def factory():
        factories.append(1)
        return build(
            sentiment=counting(FakeSentimentModel),
            summary=counting(FakeSummaryModel),
            topic=counting(FakeTopicModel),
        )

    engine = AnalysisEngine(factory)
    assert loads == []
    assert engine.start() is engine.start()
    assert start_and_wait(engine) is EngineState.READY
    engine.analyze("The food was good")
    assert sorted(loads) == ["FakeSentimentModel", "FakeSummaryModel", "FakeTopicModel"]
    assert factories == [1]


def test_state_is_loading_until_warm_up_ends(build):
    release = Event()
    slow = LazyModel("slow", lambda: release.wait(5) and FakeSentimentModel())
    engine = AnalysisEngine(lambda: build(sentiment=slow))
    engine.start()
    assert engine.state is EngineState.LOADING
    release.set()
    assert start_and_wait(engine) is EngineState.READY


def test_one_missing_model_degrades_and_then_recovers(build):
    attempts = []

    def flaky():
        attempts.append(1)
        return fail() if len(attempts) == 1 else FakeTopicModel()

    engine = AnalysisEngine(lambda: build(topic=LazyModel("topic", flaky)))
    assert start_and_wait(engine) is EngineState.DEGRADED
    assert engine.analyze("The food was good").classification is not None
    assert engine.state is EngineState.READY


def test_short_text_does_not_hide_a_broken_summary_model(build):
    engine = AnalysisEngine(lambda: build(summary=LazyModel("summary", fail)))
    assert start_and_wait(engine) is EngineState.DEGRADED
    engine.analyze("The food was good")
    assert engine.state is EngineState.DEGRADED


def test_no_models_at_all(build):
    broken = LazyModel("broken", fail)
    engine = AnalysisEngine(lambda: build(broken, broken, broken))
    assert start_and_wait(engine) is EngineState.UNAVAILABLE


def test_validation_is_not_bypassed(build):
    with pytest.raises(InvalidInputError):
        AnalysisEngine(build).analyze("  ")
