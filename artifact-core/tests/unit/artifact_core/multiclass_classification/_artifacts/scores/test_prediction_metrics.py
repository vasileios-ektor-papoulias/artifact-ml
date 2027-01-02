import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.multiclass_classification.average import ClassAverage
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationScore
from artifact_core.multiclass_classification._artifacts.scores.prediction_metrics import (
    AccuracyScore,
    BalancedAccuracyScore,
    CohenKappaScore,
    F1Score,
    MCCScore,
    PrecisionScore,
    RecallScore,
)
from artifact_core.multiclass_classification._hyperparams.scores.prediction_metrics import (
    ClassAverageHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (AccuracyScore, 1 / 2),
        (BalancedAccuracyScore, 1 / 2),
        (MCCScore, 3 / 10),
        (CohenKappaScore, 3 / 11),
    ],
)
def test_compute(
    resource_spec: ClassSpecProtocol,
    resources: MulticlassClassificationArtifactResources,
    artifact_class: type[MulticlassClassificationScore[NoArtifactHyperparams]],
    expected: float,
) -> None:
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NoArtifactHyperparams())
    assert artifact.compute(resources=resources) == pytest.approx(expected)


@pytest.mark.parametrize(
    "artifact_class, average, expected",
    [
        (PrecisionScore, ClassAverage.MACRO, 1 / 2),
        (PrecisionScore, ClassAverage.WEIGHTED, 5 / 8),
        (PrecisionScore, ClassAverage.MICRO, 1 / 2),
        (RecallScore, ClassAverage.MACRO, 1 / 2),
        (RecallScore, ClassAverage.WEIGHTED, 1 / 2),
        (RecallScore, ClassAverage.MICRO, 1 / 2),
        (F1Score, ClassAverage.MACRO, 4 / 9),
        (F1Score, ClassAverage.WEIGHTED, 1 / 2),
        (F1Score, ClassAverage.MICRO, 1 / 2),
    ],
)
def test_compute_average(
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
