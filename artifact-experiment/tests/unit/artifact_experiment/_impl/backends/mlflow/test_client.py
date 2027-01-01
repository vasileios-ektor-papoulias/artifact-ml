from collections.abc import Callable

import pytest
from artifact_experiment._impl.backends.mlflow.adapter import (
    InactiveMlflowRunError,
    MlflowNativeRun,
    MlflowRunAdapter,
)
from artifact_experiment._impl.backends.mlflow.client import MlflowTrackingClient
from mlflow.entities import RunStatus
from pytest_mock import MockerFixture, MockType


def test_build_valid(mocker: MockerFixture) -> None:
    run = mocker.Mock(spec_set=MlflowRunAdapter)
    build_run = mocker.patch.object(target=MlflowRunAdapter, attribute="build", return_value=run)
    client = MlflowTrackingClient.build(experiment_id="experiment", run_id="run")
    client.stop()
    build_run.assert_called_once_with(experiment_id="experiment", run_id="run")
    assert client.run is run


def test_from_native_run_valid(
    mock_client_factory: Callable[[int], MockType],
    mock_experiment: MockType,
    run_id: str,
    run_uuid: str,
) -> None:
    mlflow_client = mock_client_factory(RunStatus.RUNNING)
    native_run = MlflowNativeRun(
        client=mlflow_client,
        experiment=mock_experiment,
        run=mlflow_client.get_run(run_id=run_uuid),
    )
    client = MlflowTrackingClient.from_native_run(native_run=native_run)
    client.stop()
    assert client.run.run_id == run_id


def test_from_run_uuid_valid(
    mock_client_factory: Callable[[int], MockType], run_id: str, run_uuid: str
) -> None:
    mlflow_client = mock_client_factory(RunStatus.RUNNING)
    client = MlflowTrackingClient.from_run_uuid(client=mlflow_client, run_uuid=run_uuid)
    client.log_score(score=0.5, name="accuracy")
    client.stop()
    assert client.run.run_id == run_id
    mlflow_client.create_run.assert_not_called()
    mlflow_client.log_metric.assert_called_once_with(
        run_id=run_uuid, key="artifact_ml/artifacts/scores/accuracy", value=0.5, step=1
    )
    mlflow_client.set_terminated.assert_called_once_with(run_id=run_uuid)


@pytest.mark.parametrize(
    "status", [RunStatus.FINISHED, RunStatus.FAILED, RunStatus.KILLED, RunStatus.SCHEDULED]
)
def test_from_run_uuid_raises(
    mock_client_factory: Callable[[int], MockType], run_uuid: str, status: int
) -> None:
    client = mock_client_factory(status)
    with pytest.raises(InactiveMlflowRunError):
        MlflowTrackingClient.from_run_uuid(client=client, run_uuid=run_uuid)
