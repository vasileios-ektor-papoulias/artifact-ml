from collections.abc import Callable, Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.curves import (
    OneVsRestCurveCalculator,
)
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.plotter import (
    OneVsRestCurvePlotter,
)
from artifact_core._libs.artifacts.shared.threshold_variation.curve_drawer import CurveConfig
from matplotlib.figure import Figure


def _check_plots(class_to_plot: Mapping[str, Figure], class_to_array: Mapping[str, Array]) -> None:
    assert list(class_to_plot) == ["A", "B", "C"]
    for class_name, plot in class_to_plot.items():
        ax = plot.axes[0]
        assert ax.get_title().endswith(f"Curve: {class_name}")
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_xydata(), dtype=float), class_to_array[class_name][:, :2]
        )
        assert ax.lines[0].get_color() == "red"


def test_plot_roc_curves(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    class_names = ["A", "B", "C"]
    _check_plots(
        class_to_plot=OneVsRestCurvePlotter.plot_roc_curves(
            true=true, probs=probs, class_names=class_names, config=CurveConfig(color="red")
        ),
        class_to_array=OneVsRestCurveCalculator.compute_roc_curves(
            true=true, probs=probs, class_names=class_names
        ),
    )


def test_plot_pr_curves(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    class_names = ["A", "B", "C"]
    _check_plots(
        class_to_plot=OneVsRestCurvePlotter.plot_pr_curves(
            true=true, probs=probs, class_names=class_names, config=CurveConfig(color="red")
        ),
        class_to_array=OneVsRestCurveCalculator.compute_pr_curves(
            true=true, probs=probs, class_names=class_names
        ),
    )


@pytest.mark.parametrize(
    "plot, expected_note",
    [
        (OneVsRestCurvePlotter.plot_roc_curves, "Curve: C (needs both classes)"),
        (OneVsRestCurvePlotter.plot_pr_curves, "Curve: C (needs items of the class)"),
    ],
)
def test_plot_curves_of_a_class_without_items(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
    plot: Callable[..., dict[str, Figure]],
    expected_note: str,
) -> None:
    result = plot(true=dict.fromkeys(true, 0) | {0: 1}, probs=probs, class_names=["A", "B", "C"])
    ax = result["C"].axes[0]
    assert len(ax.lines) == 0
    assert ax.texts[0].get_text().endswith(expected_note)
