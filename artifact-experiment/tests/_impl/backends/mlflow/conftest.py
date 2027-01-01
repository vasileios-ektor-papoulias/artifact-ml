from collections.abc import Callable
from unittest.mock import MagicMock

import pytest
from mlflow.entities import Experiment, Run, RunStatus
from mlflow.tracking import MlflowClient
from pytest_mock import MockerFixture


@pytest.fixture
def experiment_id() -> str:
    return "exp1"


@pytest.fixture
def experiment_uuid() -> str:
    return "exp1_uuid"


@pytest.fixture
def run_id() -> str:
    return "run1"


@pytest.fixture
def run_uuid() -> str:
    return "run1_uuid"


@pytest.fixture
def mock_experiment(mocker: MockerFixture, experiment_id: str, experiment_uuid: str) -> MagicMock:
    mock_experiment = mocker.MagicMock(spec=Experiment)
    mock_experiment.name = experiment_id
    mock_experiment.experiment_id = experiment_uuid
    return mock_experiment


@pytest.fixture
def mock_run_factory(
    mocker: MockerFixture, experiment_uuid: str, run_id: str, run_uuid: str
) -> Callable[[RunStatus], MagicMock]:
    def _factory(status: RunStatus) -> MagicMock:
        mock_run_info = mocker.MagicMock()
        mock_run_info.run_id = run_uuid
        mock_run_info.run_name = run_id
        mock_run_info.experiment_id = experiment_uuid
        mock_run_info.status = RunStatus.to_string(status)
        mock_run = mocker.MagicMock(spec=Run)
        mock_run.info = mock_run_info
        return mock_run

    return _factory


@pytest.fixture
def mock_client_factory(
    mocker: MockerFixture,
    mock_experiment: MagicMock,
    mock_run_factory: Callable[[RunStatus], MagicMock],
    experiment_uuid: str,
    run_uuid: str,
) -> Callable[[RunStatus], MagicMock]:
    def _factory(status: RunStatus) -> MagicMock:
        mock_run = mock_run_factory(status)

        def get_run(run_id: str) -> MagicMock:
            if run_id != run_uuid:
                raise ValueError(f"Run {run_id} not found")
            return mock_run

        def get_experiment(experiment_id: str) -> MagicMock:
            if experiment_id != experiment_uuid:
                raise ValueError(f"Experiment {experiment_id} not found")
            return mock_experiment

        mock_client = mocker.MagicMock(spec=MlflowClient)
        mock_client.get_run.side_effect = get_run
        mock_client.get_experiment.side_effect = get_experiment
        mock_client.get_metric_history.return_value = []
        return mock_client

    return _factory
