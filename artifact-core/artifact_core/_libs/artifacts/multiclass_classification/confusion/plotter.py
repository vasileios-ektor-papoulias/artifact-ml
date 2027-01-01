from collections.abc import Hashable, Mapping, Sequence

from matplotlib.figure import Figure

from artifact_core._libs.artifacts.multiclass_classification.confusion.calculator import (
    MulticlassConfusionCalculator,
)
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.artifacts.shared.confusion.plotter import (
    ConfusionMatrixPlotConfig,
    ConfusionMatrixPlotter,
)


class MulticlassConfusionMatrixPlotter:
    @classmethod
    def plot_multiple(
        cls,
        true: Mapping[Hashable, int],
        predicted: Mapping[Hashable, int],
        class_names: Sequence[str],
        normalization_types: Sequence[ConfusionMatrixNormalizationStrategy],
        config: ConfusionMatrixPlotConfig = ConfusionMatrixPlotConfig(),
    ) -> dict[ConfusionMatrixNormalizationStrategy, Figure]:
        return {
            normalization: cls.plot(
                true=true,
                predicted=predicted,
                class_names=class_names,
                normalization=normalization,
                config=config,
            )
            for normalization in normalization_types
        }

    @staticmethod
    def plot(
        true: Mapping[Hashable, int],
        predicted: Mapping[Hashable, int],
        class_names: Sequence[str],
        normalization: ConfusionMatrixNormalizationStrategy,
        config: ConfusionMatrixPlotConfig = ConfusionMatrixPlotConfig(),
    ) -> Figure:
        arr_cm = MulticlassConfusionCalculator.compute(
            true=true,
            predicted=predicted,
            n_classes=len(class_names),
            normalization=normalization,
        )
        return ConfusionMatrixPlotter.plot(
            arr_cm=arr_cm, class_names=class_names, normalization=normalization, config=config
        )
