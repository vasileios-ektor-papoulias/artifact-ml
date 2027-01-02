import os

import pytest
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.plots import ClearMLPlotLogger
from artifact_experiment._impl.backends.clear_ml.stores.plots import ClearMLPlotStore
from matplotlib.figure import Figure
from pytest_mock import MockerFixture

PATH = os.path.join("artifacts", "plots", "PDF")
PLOT = Figure()


@pytest.mark.parametrize("logged_iterations, expected_first", [([], 0), ([0], 1), ([2, 1], 3)])
def test_log_valid(
    mocker: MockerFixture, logged_iterations: list[int], expected_first: int
) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    run.get_exported_plots.return_value = ClearMLPlotStore.build(
        raw_plot_data=[{"metric": PATH, "iter": iteration} for iteration in logged_iterations]
    )
    run.claim_iteration.return_value = 7
    ClearMLPlotLogger(run=run).log(item_name="PDF", item=PLOT)
    run.claim_iteration.assert_called_once_with(path=PATH, get_first=mocker.ANY)
    assert run.claim_iteration.call_args.kwargs["get_first"]() == expected_first
    run.log_plot.assert_called_once_with(plot=PLOT, title=PATH, series="plot", iteration=7)
