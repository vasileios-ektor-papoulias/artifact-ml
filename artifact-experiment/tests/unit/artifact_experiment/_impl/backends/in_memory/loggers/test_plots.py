import os

import pytest
from artifact_experiment._impl.backends.in_memory.adapter import InMemoryRunAdapter
from artifact_experiment._impl.backends.in_memory.loggers.plots import InMemoryPlotLogger
from pytest_mock import MockerFixture

from tests._support.tracking.results import PLOT


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=InMemoryRunAdapter, experiment_id="experiment", run_id="run")
    run.search_plot_store.return_value = ["key"] * n_logged
    InMemoryPlotLogger(run=run).log(item_name="RESULT", item=PLOT)
    path = os.path.join("experiment/run", "plots/RESULT")
    run.search_plot_store.assert_called_once_with(store_path=path)
    run.log_plot.assert_called_once_with(path=f"{path}/{expected_step}", plot=PLOT)
