from collections.abc import Callable
from threading import Event
from unittest.mock import MagicMock

import pytest
from artifact_experiment._impl.backends.mlflow.adapter import InactiveMlflowRunError
from artifact_experiment._impl.backends.mlflow.client import MlflowTrackingClient
from mlflow.entities import RunStatus


@pytest.mark.unit
def test_from_run_uuid(
    mock_client_factory: Callable[[RunStatus], MagicMock],
    experiment_id: str,
    run_id: str,
    run_uuid: str,
):
    mock_client = mock_client_factory(RunStatus.RUNNING)
    tracking_client = MlflowTrackingClient.from_run_uuid(client=mock_client, run_uuid=run_uuid)
    try:
        assert isinstance(tracking_client, MlflowTrackingClient)
        assert tracking_client.run.experiment_id == experiment_id
        assert tracking_client.run.run_id == run_id
        assert tracking_client.run.run_uuid == run_uuid
        assert tracking_client.run.is_active is True
        mock_client.create_run.assert_not_called()
    finally:
        tracking_client.stop()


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
    with pytest.raises(InactiveMlflowRunError):
        MlflowTrackingClient.from_run_uuid(client=mock_client, run_uuid=run_uuid)


@pytest.mark.unit
def test_from_run_uuid_logs_to_run(
    mock_client_factory: Callable[[RunStatus], MagicMock],
    run_uuid: str,
):
    mock_client = mock_client_factory(RunStatus.RUNNING)
    metric_logged = Event()
    mock_client.log_metric.side_effect = lambda **kwargs: metric_logged.set()
    tracking_client = MlflowTrackingClient.from_run_uuid(client=mock_client, run_uuid=run_uuid)
    try:
        tracking_client.log_score(score=0.5, name="accuracy")
        assert metric_logged.wait(timeout=5), "Score was not logged by the background worker"
    finally:
        tracking_client.stop()
    mock_client.log_metric.assert_called_once_with(
        run_id=run_uuid, key="artifact_ml/artifacts/scores/accuracy", value=0.5, step=1
    )
    mock_client.set_terminated.assert_called_once_with(run_id=run_uuid)
