import os

import pytest
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.plot_collections import (
    ClearMLPlotCollectionLogger,
)
from artifact_experiment._impl.backends.clear_ml.stores.plots import ClearMLPlotStore
from matplotlib.figure import Figure
from pytest_mock import MockerFixture

PATH = os.path.join("artifacts", "plot_collections", "PDF")
FIGURES = {"first": Figure(), "second": Figure()}


@pytest.mark.parametrize("logged_iterations, expected_iteration", [([], 0), ([0], 1), ([2, 1], 3)])
def test_log_valid(
    mocker: MockerFixture, logged_iterations: list[int], expected_iteration: int
) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    run.get_exported_plots.return_value = ClearMLPlotStore.build(
        raw_plot_data=[{"metric": PATH, "iter": iteration} for iteration in logged_iterations]
    )
    ClearMLPlotCollectionLogger(run=run).log(item_name="PDF", item=FIGURES)
    assert run.log_plot.call_args_list == [
        mocker.call(plot=plot, title=PATH, series=name, iteration=expected_iteration)
        for name, plot in FIGURES.items()
    ]
