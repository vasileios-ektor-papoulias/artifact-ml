from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core.multiclass_classification._hyperparams.array_collections.confusion import (
    ConfusionMatrixCollectionHyperparams,
)


def test_build() -> None:
    hyperparams = ConfusionMatrixCollectionHyperparams.build(
        normalization_types=["ALL", ConfusionMatrixNormalizationStrategy.PRED]
    )
    assert hyperparams.normalization_types == [
        ConfusionMatrixNormalizationStrategy.ALL,
        ConfusionMatrixNormalizationStrategy.PRED,
    ]
