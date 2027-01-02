import pytest
from artifact_core._libs.artifacts.multiclass_classification.average import ClassAverage
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationScore
from artifact_core.multiclass_classification._artifacts.scores.one_vs_rest import (
    PRAUCScore,
    ROCAUCScore,
)
from artifact_core.multiclass_classification._hyperparams.scores.prediction_metrics import (
    ClassAverageHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


@pytest.mark.parametrize(
    "artifact_class, average, expected",
    [
        (ROCAUCScore, ClassAverage.MACRO, 2 / 3),
        (ROCAUCScore, ClassAverage.WEIGHTED, 3 / 4),
        (ROCAUCScore, ClassAverage.MICRO, 23 / 32),
        (PRAUCScore, ClassAverage.MACRO, 11 / 18),
        (PRAUCScore, ClassAverage.WEIGHTED, 17 / 24),
        (PRAUCScore, ClassAverage.MICRO, 11 / 18),
    ],
)
def test_compute(
    resource_spec: ClassSpecProtocol,
    resources: MulticlassClassificationArtifactResources,
    artifact_class: type[MulticlassClassificationScore[ClassAverageHyperparams]],
    average: ClassAverage,
    expected: float,
) -> None:
    artifact = artifact_class(
        resource_spec=resource_spec, hyperparams=ClassAverageHyperparams(average=average)
    )
    assert artifact.compute(resources=resources) == pytest.approx(expected)
