import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationScore
from artifact_core.multiclass_classification._artifacts.scores.ground_truth_prob import (
    GroundTruthProbFirstQuartile,
    GroundTruthProbMax,
    GroundTruthProbMean,
    GroundTruthProbMedian,
    GroundTruthProbMin,
    GroundTruthProbSTD,
    GroundTruthProbThirdQuartile,
    GroundTruthProbVariance,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (GroundTruthProbMean, 0.425),
        (GroundTruthProbSTD, np.std([0.7, 0.5, 0.3, 0.2], ddof=1)),
        (GroundTruthProbVariance, np.var([0.7, 0.5, 0.3, 0.2], ddof=1)),
        (GroundTruthProbMedian, 0.4),
        (GroundTruthProbFirstQuartile, 0.275),
        (GroundTruthProbThirdQuartile, 0.55),
        (GroundTruthProbMin, 0.2),
        (GroundTruthProbMax, 0.7),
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
