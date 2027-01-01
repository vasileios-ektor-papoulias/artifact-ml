import os

import neptune
import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.neptune import adapter
from artifact_experiment._impl.backends.neptune.adapter import (
    InactiveNeptuneRunError,
    NeptuneRunAdapter,
)
from pytest_mock import MockerFixture, MockType


def _build_native_run(mocker: MockerFixture, state: str) -> MockType:
    native_run = mocker.MagicMock(spec=neptune.Run)
    native_run.fetch.return_value = {
        "sys": {"state": state},
        "artifact_ml": {"files": {"MODEL": {"1": "model"}}},
    }
    return native_run


def test_build_valid(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(target=NeptuneRunAdapter, name="_api_token", value=None)
    monkeypatch.setenv(name="NEPTUNE_API_TOKEN", value="token")
    init_run = mocker.patch.object(target=neptune, attribute="init_run")
    run = NeptuneRunAdapter.build(experiment_id="experiment", run_id="run")
    init_run.assert_called_once_with(api_token="token", project="experiment", custom_run_id="run")
    with run.native() as native_run:
        assert native_run is init_run.return_value


@pytest.mark.parametrize(
    "name, expected_key", [("experiment_id", "sys/experiment/name"), ("run_id", "sys/id")]
)
def test_id_valid(mocker: MockerFixture, name: str, expected_key: str) -> None:
    native_run = _build_native_run(mocker=mocker, state="running")
    native_run.__getitem__.return_value.fetch.return_value = "identifier"
    run = NeptuneRunAdapter.from_native_run(native_run=native_run)
    assert getattr(run, name) == getattr(run, name) == "identifier"
    native_run.__getitem__.assert_called_once_with(expected_key)


@pytest.mark.parametrize("state, n_stopped", [("running", 1), ("inactive", 0)])
def test_stop_valid(mocker: MockerFixture, state: str, n_stopped: int) -> None:
    mocker.patch.object(target=adapter.time, attribute="sleep")
    native_run = _build_native_run(mocker=mocker, state=state)
    run = NeptuneRunAdapter.from_native_run(native_run=native_run)
    assert run.is_active is (state == "running")
    run.stop()
    assert native_run.stop.call_count == n_stopped


def test_run_status_raises(mocker: MockerFixture) -> None:
    native_run = _build_native_run(mocker=mocker, state="paused")
    with pytest.raises(RuntimeError, match="Unknown Neptune run state: paused"):
        NeptuneRunAdapter.from_native_run(native_run=native_run).run_status


def test_log_valid(mocker: MockerFixture) -> None:
    native_run = _build_native_run(mocker=mocker, state="running")
    run = NeptuneRunAdapter.from_native_run(native_run=native_run)
    run.log(artifact_path=os.path.join("scores", "LOSS"), artifact=0.5)
    native_run.__getitem__.assert_called_once_with("artifact_ml/scores/LOSS")
    native_run.__getitem__.return_value.append.assert_called_once_with(0.5)


def test_log_file_valid(mocker: MockerFixture) -> None:
    native_run = _build_native_run(mocker=mocker, state="running")
    run = NeptuneRunAdapter.from_native_run(native_run=native_run)
    run.log_file(backend_dir="/files/MODEL", file=File(path_source="model.pt"))
    native_run.__getitem__.assert_called_once_with("artifact_ml/files/MODEL")
    native_run.__getitem__.return_value.upload.assert_called_once_with("model.pt", wait=True)


def test_log_raises(mocker: MockerFixture) -> None:
    native_run = _build_native_run(mocker=mocker, state="inactive")
    run = NeptuneRunAdapter.from_native_run(native_run=native_run)
    with pytest.raises(InactiveNeptuneRunError):
        run.log(artifact_path="LOSS", artifact=0.5)
    with pytest.raises(InactiveNeptuneRunError):
        run.log_file(backend_dir="MODEL", file=File(path_source="model.pt"))
    native_run.__getitem__.assert_not_called()


@pytest.mark.parametrize(
    "backend_path, expected", [("files/MODEL", {"1": "model"}), ("files/TABLE", {})]
)
def test_get_namespace_data_valid(
    mocker: MockerFixture, backend_path: str, expected: dict[str, str]
) -> None:
    native_run = _build_native_run(mocker=mocker, state="running")
    run = NeptuneRunAdapter.from_native_run(native_run=native_run)
    assert run.get_namespace_data(backend_path=backend_path) == expected
