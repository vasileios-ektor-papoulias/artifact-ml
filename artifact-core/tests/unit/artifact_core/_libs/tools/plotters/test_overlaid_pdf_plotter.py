from io import BytesIO

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.plotters.overlaid_pdf_plotter import (
    OverlaidPDFConfig,
    OverlaidPDFPlotter,
)
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle


@pytest.fixture
def arr_pdf() -> Array:
    return np.array(
        [[0, 0, 1, 0.4, 0.3], [0, 1, 2, 0.6, 0.5], [1, 5, 7, 0.2, 0.2], [1, 7, 9, 0.3, 0.2]]
    )


@pytest.fixture
def arr_curves() -> Array:
    return np.array([[0, 0, 0.1], [0, 2, 0.2], [1, 5, 0.3], [1, 7, 0.5], [1, 9, 0.4]])


@pytest.mark.parametrize("enable_kde, expected_series_of_lines", [(True, [0, 1]), (False, [])])
def test_plot_overlaid_pdf(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    arr_pdf: Array,
    arr_curves: Array,
    enable_kde: bool,
    expected_series_of_lines: list[int],
) -> None:
    config = OverlaidPDFConfig(
        plot_color_a="blue",
        plot_color_b="orange",
        label_a="Dataset A",
        label_b="Dataset B",
        cts_density_enable_kde=enable_kde,
    )
    result = OverlaidPDFPlotter.plot_overlaid_pdf(
        arr_pdf=arr_pdf, arr_curves=arr_curves, config=config
    )
    ax = result.axes[0]
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    np.testing.assert_allclose([bar.get_x() for bar in bars], arr_pdf[:, 1])
    np.testing.assert_allclose([bar.get_height() for bar in bars], arr_pdf[:, 3])
    assert [to_hex(c=bar.get_facecolor()) for bar in bars] == [
        *2 * [to_hex(c="blue")],
        *2 * [to_hex(c="orange")],
    ]
    assert len(ax.lines) == len(expected_series_of_lines)
    for line, series in zip(ax.lines, expected_series_of_lines):
        np.testing.assert_allclose(
            np.asarray(line.get_xydata(), dtype=float),
            arr_curves[arr_curves[:, 0] == series, 1:],
        )
    legend = ax.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["Dataset A", "Dataset B"]


@pytest.mark.parametrize(
    "feature_name, expected_title",
    [(None, "PDF Comparison"), ("my_feature", "PDF Comparison: my_feature")],
)
def test_plot_overlaid_pdf_title(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    arr_pdf: Array,
    arr_curves: Array,
    feature_name: str | None,
    expected_title: str,
) -> None:
    result = OverlaidPDFPlotter.plot_overlaid_pdf(
        arr_pdf=arr_pdf, arr_curves=arr_curves, feature_name=feature_name
    )
    assert [text.get_text() for text in result.texts] == [expected_title]


def test_plot_overlaid_pdf_title_with_dollar_signs(
    set_agg_backend: None, close_all_figs_after_test: None, arr_pdf: Array, arr_curves: Array
) -> None:
    result = OverlaidPDFPlotter.plot_overlaid_pdf(
        arr_pdf=arr_pdf, arr_curves=arr_curves, feature_name=r"$\price$"
    )
    result.savefig(fname=BytesIO())  # raises if the name is read as a formula
    assert [text.get_text() for text in result.texts] == [r"PDF Comparison: $\price$"]
