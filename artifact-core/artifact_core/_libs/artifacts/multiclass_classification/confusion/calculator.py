from collections.abc import Hashable, Mapping, Sequence

from sklearn.metrics import confusion_matrix

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
    ConfusionMatrixNormalizer,
)
from artifact_core._utils.collections.map_aligner import MapAligner


class MulticlassConfusionCalculator:
    @classmethod
    def compute_multiple(
        cls,
        true: Mapping[Hashable, int],
        predicted: Mapping[Hashable, int],
        n_classes: int,
        normalization_types: Sequence[ConfusionMatrixNormalizationStrategy],
    ) -> dict[ConfusionMatrixNormalizationStrategy, Array]:
        return {
            normalization: cls.compute(
                true=true, predicted=predicted, n_classes=n_classes, normalization=normalization
            )
            for normalization in normalization_types
        }

    @staticmethod
    def compute(
        true: Mapping[Hashable, int],
        predicted: Mapping[Hashable, int],
        n_classes: int,
        normalization: ConfusionMatrixNormalizationStrategy,
    ) -> Array:
        _, y_true, y_pred = MapAligner.align(left=true, right=predicted)
        arr_cm = confusion_matrix(y_true=y_true, y_pred=y_pred, labels=range(n_classes))
        return ConfusionMatrixNormalizer.normalize_cm(arr_cm=arr_cm, normalization=normalization)
