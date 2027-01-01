from collections.abc import Hashable, Mapping

import numpy as np
from artifact_core._libs.artifacts.multiclass_classification.confusion.calculator import (
    MulticlassConfusionCalculator,
)
from artifact_core._libs.artifacts.multiclass_classification.confusion.plotter import (
    MulticlassConfusionMatrixPlotter,
)
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.artifacts.shared.confusion.plotter import ConfusionMatrixPlotConfig


def test_plot_multiple(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, int],
    predicted: Mapping[Hashable, int],
) -> None:
    normalization_types = list(ConfusionMatrixNormalizationStrategy)
    plots = MulticlassConfusionMatrixPlotter.plot_multiple(
        true=true,
        predicted=predicted,
        class_names=["A", "B", "C"],
        normalization_types=normalization_types,
        config=ConfusionMatrixPlotConfig(title="Custom Title"),
    )
    arrays = MulticlassConfusionCalculator.compute_multiple(
        true=true, predicted=predicted, n_classes=3, normalization_types=normalization_types
    )
    assert list(plots) == normalization_types
    for normalization, plot in plots.items():
        ax = plot.axes[0]
        assert ax.get_title() == "Custom Title"
        assert [label.get_text() for label in ax.get_xticklabels()] == ["A", "B", "C"]
        np.testing.assert_allclose(abs(np.asarray(ax.images[0].get_array())), arrays[normalization])
