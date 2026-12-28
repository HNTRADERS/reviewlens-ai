from concurrent.futures import ThreadPoolExecutor
from time import sleep

import pytest

from reviewlens.exceptions import ModelLoadError
from reviewlens.models import LazyModel


def test_model_is_loaded_once_under_concurrent_use():
    loads = []

    def load():
        sleep(0.05)
        loads.append(1)
        return object()

    model = LazyModel("m", load)
    assert loads == []
    with ThreadPoolExecutor(8) as pool:
        instances = list(pool.map(lambda _: model.get(), range(8)))
    assert len(loads) == 1
    assert len({id(i) for i in instances}) == 1


def test_failed_load_is_typed_and_can_be_retried():
    attempts = []

    def load():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("connection reset")
        return "ready"

    model = LazyModel("m", load)
    with pytest.raises(ModelLoadError) as caught:
        model.get()
    assert "connection reset" in caught.value.detail
    assert "connection reset" not in str(caught.value)
    assert model.get() == "ready"
