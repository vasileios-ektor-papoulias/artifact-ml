from collections.abc import Callable
from unittest.mock import MagicMock

import pytest
from artifact_experiment._impl.backends.mlflow.adapter import (
    InactiveMlflowRunError,
    MlflowRunAdapter,
)
from mlflow.entities import RunStatus
from pytest_mock import MockerFixture


@pytest.mark.unit
def test_from_run_uuid(
    mocker: MockerFixture,
    mock_client_factory: Callable[[RunStatus], MagicMock],
    experiment_id: str,
    experiment_uuid: str,
    run_id: str,
    run_uuid: str,
):
    mock_env_var_reader = mocker.patch(
        "artifact_experiment._impl.backends.mlflow.adapter.EnvVarReader.get"
    )
    mock_client = mock_client_factory(RunStatus.RUNNING)
    adapter = MlflowRunAdapter.from_run_uuid(client=mock_client, run_uuid=run_uuid)
    assert isinstance(adapter, MlflowRunAdapter)
    assert adapter.experiment_id == experiment_id
    assert adapter.experiment_uuid == experiment_uuid
    assert adapter.run_id == run_id
    assert adapter.run_uuid == run_uuid
    assert adapter.is_active is True
    with adapter.native() as native_run:
        assert native_run.client is mock_client
    mock_client.get_run.assert_called_once_with(run_id=run_uuid)
    mock_client.get_experiment.assert_called_once_with(experiment_id=experiment_uuid)
    mock_client.create_experiment.assert_not_called()
    mock_client.create_run.assert_not_called()
    mock_env_var_reader.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    "status",
    [RunStatus.FINISHED, RunStatus.FAILED, RunStatus.KILLED, RunStatus.SCHEDULED],
)
def test_from_run_uuid_inactive_run(
    mock_client_factory: Callable[[RunStatus], MagicMock],
    run_uuid: str,
    status: RunStatus,
):
    mock_client = mock_client_factory(status)
    with pytest.raises(InactiveMlflowRunError, match=RunStatus.to_string(status)):
        MlflowRunAdapter.from_run_uuid(client=mock_client, run_uuid=run_uuid)


@pytest.mark.unit
def test_from_run_uuid_logs_to_run(
    mock_client_factory: Callable[[RunStatus], MagicMock],
    run_uuid: str,
):
    mock_client = mock_client_factory(RunStatus.RUNNING)
    adapter = MlflowRunAdapter.from_run_uuid(client=mock_client, run_uuid=run_uuid)
    adapter.log_score(backend_path="scores/accuracy", value=0.5, step=1)
    mock_client.log_metric.assert_called_once_with(
        run_id=run_uuid, key="artifact_ml/scores/accuracy", value=0.5, step=1
    )
