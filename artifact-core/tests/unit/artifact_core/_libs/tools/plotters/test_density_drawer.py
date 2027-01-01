import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.plotters.density_drawer import DensityDrawer
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


@pytest.mark.parametrize(
    "arr_bins",
    [
        np.array([[0.0, 1.0, 0.1, 0.2], [1.0, 2.0, 0.5, 0.4], [2.0, 4.0, 0.2, 0.1]]),
        np.array([[0.0, 1.0, 1.0, np.nan]]),
        np.empty(shape=(0, 4)),
    ],
)
def test_draw_bins(set_agg_backend: None, close_all_figs_after_test: None, arr_bins: Array) -> None:
    _, ax = plt.subplots()
    DensityDrawer.draw_bins(ax=ax, arr_bins=arr_bins, color="olive", alpha=0.5)
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    np.testing.assert_allclose([bar.get_x() for bar in bars], arr_bins[:, 0])
    np.testing.assert_allclose([bar.get_height() for bar in bars], arr_bins[:, 2])
    assert len(ax.lines) == 0


@pytest.mark.parametrize(
    "smoothed_density, expected_n_lines",
    [([0.1, 0.4, 0.4, 0.1], 1), ([0.1, 0.4], 1), ([np.nan, np.nan], 0), ([], 0)],
)
def test_draw_curve(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    smoothed_density: list[float],
    expected_n_lines: int,
) -> None:
    left_edges = np.arange(len(smoothed_density), dtype=float)
    arr_curve = np.column_stack(
        [left_edges, left_edges + 1, np.zeros(len(smoothed_density)), smoothed_density]
    )
    _, ax = plt.subplots()
    DensityDrawer.draw_curve(ax=ax, arr_curve=arr_curve, color="olive")
    assert len(ax.patches) == 0
    assert len(ax.lines) == expected_n_lines
    for line in ax.lines:
        points, heights = np.asarray(line.get_xydata(), dtype=float).T
        centers = left_edges + 0.5
        np.testing.assert_allclose(
            np.interp(x=centers, xp=points, fp=heights), smoothed_density, atol=0.01
        )
