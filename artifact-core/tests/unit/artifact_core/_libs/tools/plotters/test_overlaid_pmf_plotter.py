from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.tools.calculators.pmf_calculator import PMFCalculator
from artifact_core._libs.tools.plotters.overlaid_pmf_plotter import (
    OverlaidPMFConfig,
    OverlaidPMFPlotter,
)
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


@pytest.mark.parametrize(
    "data_a, data_b, feature_name, unique_categories",
    [
        (["A", "B", "A", "C"], ["B", "C", "C", "A"], None, ["A", "B", "C"]),
        (["A", "B", "A", "C"], ["B", "C", "C", "A"], "category", ["A", "B", "C"]),
        (["X", "Y", "Z"], ["X", "X", "Y"], "test", ["X", "Y", "Z"]),
    ],
)
def test_plot_overlaid_pmf_returns_figure(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    data_a: list[str],
    data_b: list[str],
    feature_name: str | None,
    unique_categories: Sequence[str],
) -> None:
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(data_a), pd.Series(data_b)], unique_categories=unique_categories
    )
    result = OverlaidPMFPlotter.plot_overlaid_pmf(
        arr_pmf=arr_pmf,
        feature_name=feature_name,
        unique_categories=unique_categories,
    )
    assert isinstance(result, Figure)


@pytest.mark.parametrize(
    "feature_name, expected_title",
    [
        (None, "PMF Comparison"),
        ("my_feature", "PMF Comparison: my_feature"),
        ("test", "PMF Comparison: test"),
    ],
)
def test_plot_overlaid_pmf_title(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    feature_name: str | None,
    expected_title: str,
) -> None:
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(["A", "B", "A", "C"]), pd.Series(["B", "C", "C", "A"])],
        unique_categories=["A", "B", "C"],
    )
    result = OverlaidPMFPlotter.plot_overlaid_pmf(
        arr_pmf=arr_pmf, unique_categories=["A", "B", "C"], feature_name=feature_name
    )
    title_texts = [t.get_text() for t in result.texts]
    assert expected_title in title_texts


def test_plot_overlaid_pmf_with_custom_config(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(["A", "B", "A", "C"]), pd.Series(["B", "C", "C", "A"])],
        unique_categories=["A", "B", "C"],
    )
    config = OverlaidPMFConfig(
        plot_color_a="purple",
        plot_color_b="yellow",
        label_a="Real",
        label_b="Synthetic",
        cat_pmf_bar_width=0.3,
    )
    result = OverlaidPMFPlotter.plot_overlaid_pmf(
        arr_pmf=arr_pmf, unique_categories=["A", "B", "C"], config=config
    )
    assert isinstance(result, Figure)


def test_plot_overlaid_pmf_has_legend(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(["A", "B", "A", "C"]), pd.Series(["B", "C", "C", "A"])],
        unique_categories=["A", "B", "C"],
    )
    result = OverlaidPMFPlotter.plot_overlaid_pmf(
        arr_pmf=arr_pmf, unique_categories=["A", "B", "C"]
    )
    ax = result.axes[0]
    legend = ax.get_legend()
    assert legend is not None


def test_plot_overlaid_pmf_has_two_bar_groups(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(["A", "B", "B"]), pd.Series(["A", "B", "C"])],
        unique_categories=["A", "B", "C"],
    )
    result = OverlaidPMFPlotter.plot_overlaid_pmf(
        arr_pmf=arr_pmf, unique_categories=["A", "B", "C"]
    )
    ax = result.axes[0]
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    np.testing.assert_allclose([bar.get_height() for bar in bars], arr_pmf[:, 2])
    assert [label.get_text() for label in ax.get_xticklabels()] == ["A", "B", "C"]
