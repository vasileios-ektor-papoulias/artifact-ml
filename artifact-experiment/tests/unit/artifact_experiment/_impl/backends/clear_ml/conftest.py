import pytest
from clearml import Task
from pytest_mock import MockerFixture, MockType


@pytest.fixture
def task(mocker: MockerFixture) -> MockType:
    task = mocker.Mock(spec=Task, id="run_uuid", project="experiment_uuid", artifacts={})
    task.get_status.return_value = "in_progress"
    return task
