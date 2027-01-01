import os

import pytest
from artifact_experiment._impl.backends.in_memory.adapter import InMemoryRunAdapter
from artifact_experiment._impl.backends.in_memory.loggers.arrays import InMemoryArrayLogger
from pytest_mock import MockerFixture

from tests._support.tracking.results import ARRAY


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=InMemoryRunAdapter, experiment_id="experiment", run_id="run")
    run.search_array_store.return_value = ["key"] * n_logged
    InMemoryArrayLogger(run=run).log(item_name="RESULT", item=ARRAY)
    path = os.path.join("experiment/run", "arrays/RESULT")
    run.search_array_store.assert_called_once_with(store_path=path)
    run.log_array.assert_called_once_with(path=f"{path}/{expected_step}", array=ARRAY)
