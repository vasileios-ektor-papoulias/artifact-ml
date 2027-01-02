import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationScore
from artifact_core.multiclass_classification._artifacts.scores.probability_metrics import (
    LogLossScore,
    TopKAccuracyScore,
)
from artifact_core.multiclass_classification._hyperparams.scores.probability_metrics import (
    TopKAccuracyHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (LogLossScore, -np.log([0.7, 0.5, 0.3, 0.2]).mean()),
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


@pytest.mark.parametrize("k, expected", [(1, 1 / 2), (2, 3 / 4), (3, 1)])
def test_compute_top_k_accuracy(
    resource_spec: ClassSpecProtocol,
    resources: MulticlassClassificationArtifactResources,
    k: int,
    expected: float,
) -> None:
    artifact = TopKAccuracyScore(
        resource_spec=resource_spec, hyperparams=TopKAccuracyHyperparams(k=k)
    )
    assert artifact.compute(resources=resources) == pytest.approx(expected)
