import os
from collections.abc import Callable

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.mlflow import adapter
from artifact_experiment._impl.backends.mlflow.adapter import (
    InactiveMlflowRunError,
    MlflowNativeRun,
    MlflowRunAdapter,
)
from mlflow.entities import RunStatus
from pytest_mock import MockerFixture, MockType

INACTIVE_STATUSES = [RunStatus.FINISHED, RunStatus.FAILED, RunStatus.KILLED, RunStatus.SCHEDULED]


@pytest.fixture
def tracking_uri(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(target=MlflowRunAdapter, name="_tracking_uri", value=None)
    monkeypatch.setenv(name="MLFLOW_TRACKING_URI", value="http://localhost:5000")
    return "http://localhost:5000"


@pytest.mark.parametrize("experiment_exists", [False, True])
@pytest.mark.parametrize("run_exists", [False, True])
def test_build_valid(
    mocker: MockerFixture,
    mock_client_factory: Callable[[int], MockType],
    mock_experiment: MockType,
    experiment_id: str,
    experiment_uuid: str,
    run_id: str,
    run_uuid: str,
    tracking_uri: str,
    experiment_exists: bool,
    run_exists: bool,
) -> None:
    client = mock_client_factory(RunStatus.RUNNING)
    native_run = client.get_run(run_id=run_uuid)
    client.get_experiment_by_name.return_value = mock_experiment if experiment_exists else None
    client.create_experiment.return_value = experiment_uuid
    client.search_runs.return_value = [native_run] if run_exists else []
    client.create_run.return_value = native_run
    client_class = mocker.patch.object(
        target=adapter, attribute="MlflowClient", return_value=client
    )
    run = MlflowRunAdapter.build(experiment_id=experiment_id, run_id=run_id)
    assert run.experiment_id == experiment_id
    assert run.experiment_uuid == experiment_uuid
    assert run.run_id == run_id
    assert run.run_uuid == run_uuid
    assert run.run_status == "RUNNING"
    assert run.is_active
    client_class.assert_called_once_with(tracking_uri=tracking_uri)
    client.get_experiment_by_name.assert_called_once_with(name=experiment_id)
    client.search_runs.assert_called_once_with(
        experiment_ids=[experiment_uuid], filter_string=f"tags.mlflow.runName = '{run_id}'"
    )
    assert client.create_experiment.call_args_list == (
        [] if experiment_exists else [mocker.call(name=experiment_id)]
    )
    assert client.create_run.call_args_list == (
        [] if run_exists else [mocker.call(experiment_id=experiment_uuid, run_name=run_id)]
    )


@pytest.mark.parametrize("status", INACTIVE_STATUSES)
def test_build_raises(
    mocker: MockerFixture,
    mock_client_factory: Callable[[int], MockType],
    mock_experiment: MockType,
    run_id: str,
    run_uuid: str,
    tracking_uri: str,
    status: int,
) -> None:
    client = mock_client_factory(status)
    client.get_experiment_by_name.return_value = mock_experiment
    client.search_runs.return_value = [client.get_run(run_id=run_uuid)]
    mocker.patch.object(target=adapter, attribute="MlflowClient", return_value=client)
    with pytest.raises(
        InactiveMlflowRunError, match=f"{run_id} already exists .* {RunStatus.to_string(status)}"
    ):
        MlflowRunAdapter.build(experiment_id="exp1", run_id=run_id)


def test_from_run_uuid_valid(
    mocker: MockerFixture,
    mock_client_factory: Callable[[int], MockType],
    experiment_id: str,
    experiment_uuid: str,
    run_id: str,
    run_uuid: str,
) -> None:
    read_env_var = mocker.patch.object(target=adapter.EnvVarReader, attribute="get")
    client = mock_client_factory(RunStatus.RUNNING)
    run = MlflowRunAdapter.from_run_uuid(client=client, run_uuid=run_uuid)
    assert run.experiment_id == experiment_id
    assert run.run_id == run_id
    assert run.is_active
    with run.native() as native_run:
        assert native_run.client is client
    client.get_run.assert_called_once_with(run_id=run_uuid)
    client.get_experiment.assert_called_once_with(experiment_id=experiment_uuid)
    client.create_experiment.assert_not_called()
    client.create_run.assert_not_called()
    read_env_var.assert_not_called()


@pytest.mark.parametrize("status", INACTIVE_STATUSES)
def test_from_run_uuid_raises(
    mock_client_factory: Callable[[int], MockType], run_uuid: str, status: int
) -> None:
    client = mock_client_factory(status)
    with pytest.raises(InactiveMlflowRunError, match=RunStatus.to_string(status)):
        MlflowRunAdapter.from_run_uuid(client=client, run_uuid=run_uuid)


@pytest.fixture
def run_factory(
    mock_client_factory: Callable[[int], MockType],
    mock_experiment: MockType,
    run_uuid: str,
) -> Callable[[int], tuple[MlflowRunAdapter, MockType]]:
    def _factory(status: int) -> tuple[MlflowRunAdapter, MockType]:
        client = mock_client_factory(status)
        native_run = MlflowNativeRun(
            client=client, experiment=mock_experiment, run=client.get_run(run_id=run_uuid)
        )
        return MlflowRunAdapter.from_native_run(native_run=native_run), client

    return _factory


RunFactory = Callable[[int], tuple[MlflowRunAdapter, MockType]]


@pytest.mark.parametrize(
    "backend_path", [os.path.join("scores", "LOSS"), "scores/LOSS", "/scores/LOSS"]
)
def test_log_score_valid(run_factory: RunFactory, run_uuid: str, backend_path: str) -> None:
    run, client = run_factory(RunStatus.RUNNING)
    run.log_score(backend_path=backend_path, value=0.5, step=2)
    client.log_metric.assert_called_once_with(
        run_id=run_uuid, key="artifact_ml/scores/LOSS", value=0.5, step=2
    )


def test_log_file_valid(run_factory: RunFactory, run_uuid: str) -> None:
    run, client = run_factory(RunStatus.RUNNING)
    run.log_file(backend_dir=os.path.join("files", "MODEL"), file=File(path_source="model.pt"))
    client.log_artifact.assert_called_once_with(
        run_id=run_uuid, local_path="model.pt", artifact_path="artifact_ml/files/MODEL"
    )


def test_log_raises(run_factory: RunFactory) -> None:
    run, client = run_factory(RunStatus.FINISHED)
    with pytest.raises(InactiveMlflowRunError):
        run.log_score(backend_path="LOSS", value=0.5)
    with pytest.raises(InactiveMlflowRunError):
        run.log_file(backend_dir="MODEL", file=File(path_source="model.pt"))
    client.log_metric.assert_not_called()
    client.log_artifact.assert_not_called()


def test_get_ls_score_history_valid(run_factory: RunFactory, run_uuid: str) -> None:
    run, client = run_factory(RunStatus.RUNNING)
    history = run.get_ls_score_history(backend_path="scores/LOSS")
    assert history is client.get_metric_history.return_value
    client.get_metric_history.assert_called_once_with(
        run_id=run_uuid, key="artifact_ml/scores/LOSS"
    )


def test_get_ls_artifact_info_valid(run_factory: RunFactory, run_uuid: str) -> None:
    run, client = run_factory(RunStatus.RUNNING)
    infos = run.get_ls_artifact_info(backend_path="arrays/WEIGHTS")
    assert infos is client.list_artifacts.return_value
    client.list_artifacts.assert_called_once_with(
        run_id=run_uuid, path="artifact_ml/arrays/WEIGHTS"
    )


def test_stop_valid(
    run_factory: RunFactory, mock_client_factory: Callable[[int], MockType], run_uuid: str
) -> None:
    run, client = run_factory(RunStatus.RUNNING)
    finished_client = mock_client_factory(RunStatus.FINISHED)
    client.set_terminated.side_effect = lambda run_id: client.attach_mock(
        mock=finished_client.get_run, attribute="get_run"
    )
    run.stop()
    client.set_terminated.assert_called_once_with(run_id=run_uuid)
    assert not run.is_active
    with pytest.raises(InactiveMlflowRunError):
        run.log_score(backend_path="LOSS", value=0.5)
