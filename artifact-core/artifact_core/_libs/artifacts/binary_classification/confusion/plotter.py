from collections.abc import Hashable, Mapping, Sequence

from matplotlib.figure import Figure

from artifact_core._libs.artifacts.binary_classification.confusion.calculator import (
    NormalizedConfusionCalculator,
)
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.artifacts.shared.confusion.plotter import (
    ConfusionMatrixPlotConfig,
    ConfusionMatrixPlotter,
)


class BinaryConfusionMatrixPlotter:
    _tick_labels = ("Positive (true)", "Negative (true)")

    @classmethod
    def plot_multiple(
        cls,
        true: Mapping[Hashable, bool],
        predicted: Mapping[Hashable, bool],
        normalization_types: Sequence[ConfusionMatrixNormalizationStrategy],
        config: ConfusionMatrixPlotConfig = ConfusionMatrixPlotConfig(),
    ) -> dict[ConfusionMatrixNormalizationStrategy, Figure]:
        return {
            normalization: cls.plot(
                true=true, predicted=predicted, normalization=normalization, config=config
            )
            for normalization in normalization_types
        }

    @classmethod
    def plot(
        cls,
        true: Mapping[Hashable, bool],
        predicted: Mapping[Hashable, bool],
        normalization: ConfusionMatrixNormalizationStrategy,
        config: ConfusionMatrixPlotConfig = ConfusionMatrixPlotConfig(),
    ) -> Figure:
        arr_cm = NormalizedConfusionCalculator.compute_normalized_confusion_matrix(
            true=true, predicted=predicted, normalization=normalization
        )
        return ConfusionMatrixPlotter.plot(
            arr_cm=arr_cm,
            class_names=cls._tick_labels,
            normalization=normalization,
            config=config,
        )
