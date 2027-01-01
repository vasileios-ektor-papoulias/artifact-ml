import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.in_memory.native_run import InMemoryRun

from tests._support.tracking.results import ARRAY_COLLECTION, RESULTS


def test_init_valid() -> None:
    run = InMemoryRun(experiment_id="experiment", run_id="run")
    assert run.experiment_id == "experiment"
    assert run.run_id == "run"
    assert run.is_active
    run.is_active = False
    assert not run.is_active


@pytest.mark.parametrize("result", [*RESULTS, "file"])
def test_log_valid(result: str) -> None:
    value = {**RESULTS, "file": File(path_source="model.pt")}[result]
    run = InMemoryRun(experiment_id="experiment", run_id="run")
    getattr(run, f"log_{result}")(**{"key": "first", result: value})
    getattr(run, f"log_{result}")(**{"key": "second", result: value})
    for stored in [*RESULTS, "file"]:
        keys = ["first", "second"] if stored == result else []
        assert list(getattr(run, f"{stored}s")) == keys


def test_log_valid_store_is_a_copy() -> None:
    run = InMemoryRun(experiment_id="experiment", run_id="run")
    run.log_array_collection(key="first", array_collection=ARRAY_COLLECTION)
    run.array_collections["first"]["first"][0] = -1.0
    assert run.array_collections["first"]["first"][0] == 1.0


@pytest.mark.parametrize("result", RESULTS)
def test_log_raises(result: str) -> None:
    run = InMemoryRun(experiment_id="experiment", run_id="run")
    log = getattr(run, f"log_{result}")
    log(**{"key": "first", result: RESULTS[result]})
    with pytest.raises(ValueError, match="Artifact already registered at path first"):
        log(**{"key": "first", result: RESULTS[result]})
