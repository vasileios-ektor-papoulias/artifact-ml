from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core.multiclass_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)


def test_build() -> None:
    normalization = ConfusionMatrixNormalizationStrategy.TRUE
    expected = ConfusionMatrixHyperparams(normalization=normalization)
    assert ConfusionMatrixHyperparams.build(normalization="TRUE") == expected
    assert ConfusionMatrixHyperparams.build(normalization=normalization) == expected
