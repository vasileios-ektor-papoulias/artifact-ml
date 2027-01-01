import numpy as np
import pytest
from artifact_core._libs.tools.plotters.density_drawer import DensityDrawer
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


@pytest.mark.parametrize(
    "smoothed_density, enable_kde, expected_n_lines",
    [
        ([0.1, 0.4, 0.4, 0.1], True, 1),
        ([0.1, 0.4, 0.4, 0.1], False, 0),
        ([np.nan, np.nan, np.nan, np.nan], True, 0),
    ],
)
def test_draw(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    smoothed_density: list[float],
    enable_kde: bool,
    expected_n_lines: int,
) -> None:
    arr_bins = np.column_stack(
        [[0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], [0.1, 0.5, 0.3, 0.1], smoothed_density]
    )
    _, ax = plt.subplots()
    DensityDrawer.draw(
        ax=ax,
        arr_bins=arr_bins,
        arr_curve=arr_bins,
        color="olive",
        alpha=0.5,
        enable_kde=enable_kde,
    )
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    np.testing.assert_allclose([bar.get_x() for bar in bars], arr_bins[:, 0])
    np.testing.assert_allclose([bar.get_height() for bar in bars], arr_bins[:, 2])
    assert len(ax.lines) == expected_n_lines
