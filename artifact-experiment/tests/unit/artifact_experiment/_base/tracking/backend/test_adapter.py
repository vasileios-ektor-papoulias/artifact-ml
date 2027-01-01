from uuid import UUID

import pytest
from artifact_experiment._base.tracking.backend.adapter import InactiveRunError

from tests._support.tracking.adapter import DummyNativeRun, DummyRunAdapter


def test_build_valid() -> None:
    run = DummyRunAdapter.build(experiment_id="experiment", run_id="run")
    assert isinstance(run, DummyRunAdapter)
    assert run.experiment_id == "experiment"
    assert run.run_id == "run"


def test_build_valid_without_run_id() -> None:
    run_ids = [DummyRunAdapter.build(experiment_id="experiment").run_id for _ in range(2)]
    assert run_ids[0] != run_ids[1]
    for run_id in run_ids:
        assert str(UUID(run_id)) == run_id


def test_from_native_run_valid() -> None:
    native_run = DummyNativeRun(experiment_id="experiment", run_id="run")
    run = DummyRunAdapter.from_native_run(native_run=native_run)
    assert run.run_id == "run"
    with run.native() as yielded_run:
        assert yielded_run is native_run


@pytest.mark.parametrize(
    "arguments, expected_message",
    [({}, "Run is inactive"), ({"message": "Run ended"}, "Run ended")],
)
def test_inactive_run_error_valid(arguments: dict[str, str], expected_message: str) -> None:
    assert str(InactiveRunError(**arguments)) == expected_message
