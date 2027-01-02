import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.in_memory.adapter import (
    InactiveInMemoryRunError,
    InMemoryRunAdapter,
)
from artifact_experiment._impl.backends.in_memory.native_run import InMemoryRun

from tests._support.tracking.results import RESULTS


def test_build_valid() -> None:
    run = InMemoryRunAdapter.build(experiment_id="experiment", run_id="run")
    assert run.experiment_id == "experiment"
    assert run.run_id == "run"
    assert run.is_active
    with run.native() as native_run:
        assert isinstance(native_run, InMemoryRun)


def test_stop_valid() -> None:
    run = InMemoryRunAdapter.build(experiment_id="experiment", run_id="run")
    run.stop()
    assert not run.is_active


@pytest.mark.parametrize("result", RESULTS)
def test_log_valid(result: str) -> None:
    run = InMemoryRunAdapter.build(experiment_id="experiment", run_id="run")
    log = getattr(run, f"log_{result}")
    log(**{"path": "results\\LOSS\\1", result: RESULTS[result]})
    log(**{"path": "results/ERROR/1", result: RESULTS[result]})
    assert list(getattr(run, f"{result}s")) == ["results/LOSS/1", "results/ERROR/1"]
    assert len(getattr(run, f"ls_{result}s")) == 2
    assert getattr(run, f"n_{result}s") == 2
    search = getattr(run, f"search_{result}_store")
    assert search(store_path="results") == ["results/LOSS/1", "results/ERROR/1"]
    assert search(store_path="results\\LOSS") == ["results/LOSS/1"]
    assert search(store_path="results/OTHER") == []


@pytest.mark.parametrize("separator", ["/", "\\"])
def test_log_file_valid(separator: str) -> None:
    run = InMemoryRunAdapter.build(experiment_id="experiment", run_id="run")
    file = File(path_source="model.pt")
    store_path = separator.join(["files", "MODEL"])
    run.log_file(key=f"{store_path}/1", file=file)
    assert run.files == {"files/MODEL/1": file}
    assert run.ls_files == [file]
    assert run.n_files == 1
    assert run.search_file_store(store_path=store_path) == ["files/MODEL/1"]


def test_search_store_valid_names_with_one_beginning() -> None:
    run = InMemoryRunAdapter.build(experiment_id="experiment", run_id="run")
    run.log_score(path="scores/LOSS/1", score=0.5)
    run.log_score(path="scores/LOSS_TRAIN/1", score=0.25)
    assert run.search_score_store(store_path="scores/LOSS") == ["scores/LOSS/1"]


@pytest.mark.parametrize("result", RESULTS)
def test_log_raises_on_stopped_run(result: str) -> None:
    run = InMemoryRunAdapter.build(experiment_id="experiment", run_id="run")
    run.stop()
    with pytest.raises(InactiveInMemoryRunError, match="Run is inactive"):
        getattr(run, f"log_{result}")(**{"path": "results/LOSS/1", result: RESULTS[result]})
    assert getattr(run, f"n_{result}s") == 0


def test_log_file_raises_on_stopped_run() -> None:
    run = InMemoryRunAdapter.build(experiment_id="experiment", run_id="run")
    run.stop()
    with pytest.raises(InactiveInMemoryRunError, match="Run is inactive"):
        run.log_file(key="files/MODEL/1", file=File(path_source="model.pt"))
    assert run.n_files == 0
