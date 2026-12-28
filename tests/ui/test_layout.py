"""Checks the page's event handlers without starting a server."""

import subprocess
import sys

import pytest

from reviewlens.config import Settings
from tests.fakes import LONG_TEXT, FakeTopicModel, lazy
from ui import render
from ui.engine import AnalysisEngine
from ui.layout import HEAD, build_app
from ui.samples import SAMPLES


@pytest.fixture
def events(build):
    """The page's events by handler name, backed by fake models."""
    app = build_app(AnalysisEngine(build))
    return {event.name: event for event in app.fns.values() if event.fn}


@pytest.fixture
def run(events):
    return events["run"].fn


def test_successful_analysis(run):
    message, results, _ = run(LONG_TEXT)
    assert message == ""
    assert results.count("rl-card") == 3


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "Please enter some feedback"),
        (None, "Please provide the feedback as text"),
        ("a" * 2001, "The limit is 2,000"),
        ("یہ یونیورسٹی بہت اچھی ہے", "Only English is supported"),
    ],
)
def test_invalid_input_shows_a_message_and_no_results(run, text, expected):
    message, results, _ = run(text)
    assert expected in message
    assert results == render.initial()


def test_failed_model_does_not_hide_other_results(build):
    broken = lazy(FakeTopicModel(error=RuntimeError("boom")))
    app = build_app(AnalysisEngine(lambda: build(topic=broken)))
    run = next(event.fn for event in app.fns.values() if event.name == "run")
    _, results, _ = run(LONG_TEXT)
    assert results.count("This result is unavailable") == 1
    assert "rl-split" in results and "rl-summary" in results


def test_unexpected_error_is_reported_without_details(build):
    class Broken:
        def analyze(self, text):
            raise RuntimeError("secret detail")

    app = build_app(AnalysisEngine(Broken))
    run = next(event.fn for event in app.fns.values() if event.name == "run")
    _, results, _ = run("The food was good")
    assert "did not finish" in results and "secret" not in results


def test_controls_are_locked_during_analysis_and_released_after(events):
    locked = events["begin"].fn()[2:]
    released = events["finish"].fn()
    assert len(locked) == len(released) == 3 + len(SAMPLES)
    assert all(update["interactive"] is False for update in locked)
    assert all(update["interactive"] is True for update in released)


def test_repeat_clicks_cannot_start_parallel_analyses(events):
    assert events["begin"].trigger_mode == "once"
    assert events["run"].concurrency_limit == 1


def test_clear_resets_everything(events):
    assert events["reset"].fn() == ("", "", render.initial())


def test_samples_are_valid_inputs(validator):
    assert all(validator.validate(sample) for sample in SAMPLES.values())
    longest = max(len(sample.split()) for sample in SAMPLES.values())
    assert longest >= Settings().min_summary_words


def test_backend_never_imports_the_interface():
    code = "import sys, reviewlens; sys.exit('gradio' in sys.modules or 'ui' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_page_head_carries_the_stylesheet_unchanged():
    # Gradio's own css option would rewrite these selectors.
    assert "@property --lens-x" in HEAD
    assert ".gradio-container.gradio-container {" in HEAD
