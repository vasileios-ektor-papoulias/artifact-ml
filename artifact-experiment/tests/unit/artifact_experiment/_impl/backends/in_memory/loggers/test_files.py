import os

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.in_memory.adapter import InMemoryRunAdapter
from artifact_experiment._impl.backends.in_memory.loggers.files import InMemoryFileLogger
from pytest_mock import MockerFixture


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=InMemoryRunAdapter, experiment_id="experiment", run_id="run")
    run.search_file_store.return_value = ["key"] * n_logged
    file = File(path_source="model.pt")
    InMemoryFileLogger(run=run).log(item_name="MODEL", item=file)
    path = os.path.join("experiment/run", "MODEL")
    run.search_file_store.assert_called_once_with(store_path=path)
    run.log_file.assert_called_once_with(key=f"{path}/{expected_step}", file=file)
