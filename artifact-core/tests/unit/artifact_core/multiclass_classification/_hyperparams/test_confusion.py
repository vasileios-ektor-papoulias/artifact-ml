from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core.multiclass_classification._hyperparams.confusion import (
    ConfusionMatricesHyperparams,
    ConfusionMatrixHyperparams,
)


def test_build_confusion_matrix_hyperparams() -> None:
    normalization = ConfusionMatrixNormalizationStrategy.TRUE
    expected = ConfusionMatrixHyperparams(normalization=normalization)
    assert ConfusionMatrixHyperparams.build(normalization="TRUE") == expected
    assert ConfusionMatrixHyperparams.build(normalization=normalization) == expected


def test_build_confusion_matrices_hyperparams() -> None:
    hyperparams = ConfusionMatricesHyperparams.build(
        normalization_types=["ALL", ConfusionMatrixNormalizationStrategy.PRED]
    )
    assert hyperparams.normalization_types == [
        ConfusionMatrixNormalizationStrategy.ALL,
        ConfusionMatrixNormalizationStrategy.PRED,
    ]
