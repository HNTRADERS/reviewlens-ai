import json
import logging
import subprocess
import sys

import pytest

from reviewlens.exceptions import InvalidInputError
from reviewlens.logging_config import JsonFormatter
from reviewlens.models import LazyModel
from reviewlens.schemas import AnalysisReport, Stage
from tests.fakes import LONG_TEXT, FakeSentimentModel, FakeSummaryModel, FakeTopicModel, lazy


def broken_loader():
    raise OSError("no such model")


def test_full_report_structure(build):
    report = build().analyze(LONG_TEXT)
    assert report.is_complete
    assert report.sentiment and report.summary and report.classification
    assert set(report.durations_ms) == set(Stage)


@pytest.mark.parametrize("stage", list(Stage))
@pytest.mark.parametrize("failure", ["load", "inference"])
def test_one_failing_stage_keeps_the_other_results(build, stage, failure):
    fakes = {
        Stage.SENTIMENT: ("sentiment", FakeSentimentModel),
        Stage.SUMMARY: ("summary", FakeSummaryModel),
        Stage.CLASSIFICATION: ("topic", FakeTopicModel),
    }
    argument, fake = fakes[stage]
    if failure == "load":
        model, code = LazyModel("broken", broken_loader), "model_unavailable"
    else:
        model, code = lazy(fake(error=RuntimeError("boom"))), "inference_failed"

    report = build(**{argument: model}).analyze(LONG_TEXT)
    assert set(report.errors) == {stage}
    assert report.errors[stage].code == code
    assert "boom" not in report.errors[stage].message
    assert all(getattr(report, s.value) is not None for s in Stage if s is not stage)


def test_short_text_skips_only_the_summary(build):
    report = build().analyze("The food was good")
    assert set(report.errors) == {Stage.SUMMARY}
    assert report.errors[Stage.SUMMARY].code == "too_short_to_summarize"


def test_invalid_text_never_reaches_a_model(build):
    model = FakeSentimentModel()
    with pytest.raises(InvalidInputError):
        build(sentiment=lazy(model)).analyze("   ")
    assert model.calls == 0


def test_models_are_reused_between_requests(build):
    loads = []
    model = LazyModel("m", lambda: loads.append(1) or FakeSentimentModel())
    analyzer = build(sentiment=model)
    analyzer.analyze("The food was good")
    analyzer.analyze("The food was bad")
    assert len(loads) == 1


def test_report_rejects_a_stage_with_neither_result_nor_error(validator):
    with pytest.raises(ValueError, match="exactly one"):
        AnalysisReport(source=validator.validate("The food was good"))


def test_logs_are_structured_and_contain_no_user_text(build, caplog):
    secret = "zebra-4711"
    model = lazy(FakeSentimentModel(error=RuntimeError(f"cannot process {secret}")))
    with caplog.at_level(logging.DEBUG, logger="reviewlens"):
        build(sentiment=model).analyze(f"My code is {secret} and the food was good")
    lines = [JsonFormatter().format(record) for record in caplog.records]
    events = [json.loads(line)["event"] for line in lines]
    assert "stage_failed" in events and "analysis_finished" in events
    assert secret not in "".join(lines)


def test_importing_the_package_does_not_import_torch():
    code = "import sys, reviewlens; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
