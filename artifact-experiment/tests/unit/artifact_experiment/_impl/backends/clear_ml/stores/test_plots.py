import os
from typing import Any

import pytest
from artifact_experiment._impl.backends.clear_ml.stores.plots import ClearMLPlot, ClearMLPlotStore

PATH = os.path.join("artifact_ml", "PDF")
RAW_PLOTS = [
    {"metric": PATH, "iter": 1},
    {"metric": PATH, "iter": 0},
    {"metric": "another", "iter": 5},
]


def test_plot_valid() -> None:
    metadata: dict[str, Any] = {"metric": PATH, "iter": 1}
    plot = ClearMLPlot(dict_plot_metadata=metadata)
    assert plot.path == PATH
    assert plot.n_entries == 1
    plot.metadata["iter"] = 5
    assert plot.metadata == {"metric": PATH, "iter": 1}


@pytest.mark.parametrize("root_dir, expected_n_entries", [("artifact_ml", 2), ("", 3)])
def test_build_valid(root_dir: str, expected_n_entries: int) -> None:
    store = ClearMLPlotStore.build(raw_plot_data=RAW_PLOTS, root_dir=root_dir)
    assert store.n_entries == len(store) == len(store.ls_all_plots) == expected_n_entries
    assert store[0].path == PATH


@pytest.mark.parametrize(
    "path, expected_iterations", [("PDF", [1, 0]), (PATH, [1, 0]), ("CDF", []), ("PD", [])]
)
def test_get_valid(path: str, expected_iterations: list[int]) -> None:
    store = ClearMLPlotStore.build(raw_plot_data=RAW_PLOTS, root_dir="artifact_ml")
    assert [plot.n_entries for plot in store.get(path=path)] == expected_iterations
