from collections.abc import Sequence

import pandas as pd
import pytest
from artifact_core._libs.tools.calculators.pmf_calculator import PMFCalculator
from artifact_core._libs.tools.plotters.pmf_plotter import PMFConfig, PMFPlotter
from matplotlib.figure import Figure


@pytest.mark.parametrize(
    "data, feature_name, unique_categories",
    [
        (["A", "B", "A", "C", "B"], None, ["A", "B", "C"]),
        (["A", "B", "A", "C", "B"], "category_feature", ["A", "B", "C"]),
        (["X", "Y", "Z", "X", "X"], "another", ["X", "Y", "Z"]),
    ],
)
def test_plot_pmf_returns_figure(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    data: list[str],
    feature_name: str | None,
    unique_categories: Sequence[str],
) -> None:
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(data)], unique_categories=unique_categories
    )
    result = PMFPlotter.plot_pmf(
        arr_pmf=arr_pmf, feature_name=feature_name, unique_categories=unique_categories
    )
    assert isinstance(result, Figure)


@pytest.mark.parametrize(
    "feature_name, expected_title",
    [
        (None, "PMF"),
        ("my_feature", "PMF: my_feature"),
        ("test", "PMF: test"),
    ],
)
def test_plot_pmf_title(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    feature_name: str | None,
    expected_title: str,
) -> None:
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(["A", "B", "A", "C", "B"])], unique_categories=["A", "B", "C"]
    )
    result = PMFPlotter.plot_pmf(
        arr_pmf=arr_pmf, feature_name=feature_name, unique_categories=["A", "B", "C"]
    )
    title_texts = [t.get_text() for t in result.texts]
    assert expected_title in title_texts


def test_plot_pmf_with_custom_config(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(["A", "B", "A", "C", "B"])], unique_categories=["A", "B", "C"]
    )
    config = PMFConfig(plot_color="blue", alpha=0.5, rotation="horizontal")
    result = PMFPlotter.plot_pmf(arr_pmf=arr_pmf, unique_categories=["A", "B", "C"], config=config)
    assert isinstance(result, Figure)


def test_plot_pmf_preserves_category_order(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    unique_categories = ["A", "B", "C"]
    arr_pmf = PMFCalculator.compute(
        seq_samples=[pd.Series(["C", "A", "B", "A", "C"])], unique_categories=unique_categories
    )
    result = PMFPlotter.plot_pmf(
        arr_pmf=arr_pmf, feature_name="ordered", unique_categories=unique_categories
    )
    ax = result.axes[0]
    xticklabels = [t.get_text() for t in ax.get_xticklabels()]
    assert xticklabels == unique_categories
