import pytest
from artifact_core._libs.artifacts.multiclass_classification.average import (
    ClassAverage,
    ClassAverageLiteral,
)
from artifact_core.multiclass_classification._hyperparams.scores.prediction_metrics import (
    ClassAverageHyperparams,
)


@pytest.mark.parametrize("average", ["WEIGHTED", ClassAverage.WEIGHTED])
def test_build(average: ClassAverage | ClassAverageLiteral) -> None:
    hyperparams = ClassAverageHyperparams.build(average=average)
    assert hyperparams == ClassAverageHyperparams(average=ClassAverage.WEIGHTED)
