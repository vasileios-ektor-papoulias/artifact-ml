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


@pytest.mark.parametrize(
    "plot, compute",
    [
        (OneVsRestCurvePlotter.plot_roc_curves, OneVsRestCurveCalculator.compute_roc_curves),
        (OneVsRestCurvePlotter.plot_pr_curves, OneVsRestCurveCalculator.compute_pr_curves),
    ],
)
def test_plot_curves(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
    plot: Callable[..., dict[str, Figure]],
    compute: Callable[..., dict[str, Array]],
) -> None:
    class_names = ["A", "B", "C"]
    result = plot(true=true, probs=probs, class_names=class_names, config=CurveConfig(color="red"))
    expected = compute(true=true, probs=probs, class_names=class_names)
    assert list(result) == class_names
    for class_name, figure in result.items():
        ax = figure.axes[0]
        assert ax.get_title().endswith(f"Curve\n{class_name}")
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_xydata(), dtype=float), expected[class_name][:, :2]
        )
        assert ax.lines[0].get_color() == "red"


@pytest.mark.parametrize(
    "plot, expected_note",
    [
        (
            OneVsRestCurvePlotter.plot_roc_curves,
            "Curve\nC\n(needs items of the class and of other classes)",
        ),
        (OneVsRestCurvePlotter.plot_pr_curves, "Curve\nC\n(needs items of the class)"),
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
