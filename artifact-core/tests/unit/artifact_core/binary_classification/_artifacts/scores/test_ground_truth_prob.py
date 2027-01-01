import math

import pytest
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS, NoArtifactHyperparams
from artifact_core._libs.artifacts.classification.ground_truth_prob.stats_calculator import (
    DescriptiveStatistic,
    GroundTruthProbStatsCalculator,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationScore
from artifact_core.binary_classification._artifacts.scores.ground_truth_prob import (
    GroundTruthProbFirstQuartile,
    GroundTruthProbMax,
    GroundTruthProbMean,
    GroundTruthProbMedian,
    GroundTruthProbMin,
    GroundTruthProbSTD,
    GroundTruthProbThirdQuartile,
    GroundTruthProbVariance,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources
from pytest_mock import MockerFixture


def test_ground_truth_prob_mean_compute(
    mocker: MockerFixture,
    resource_spec: BinaryClassSpecProtocol,
    true_class_store: BinaryClassStore,
    classification_results: BinaryClassificationResults,
) -> None:
    fake_score: float = 0.65
    patch_compute = mocker.patch.object(
        target=GroundTruthProbStatsCalculator,
        attribute="compute",
        return_value=fake_score,
    )
    artifact = GroundTruthProbMean(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    resources = BinaryClassificationArtifactResources.from_stores(
        true_class_store=true_class_store,
        classification_results=classification_results,
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        stat=DescriptiveStatistic.MEAN,
        true_class_store=true_class_store,
        classification_results=classification_results,
    )
    assert result == fake_score


@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (GroundTruthProbMean, 0.76),
        (GroundTruthProbSTD, math.sqrt(0.043)),
        (GroundTruthProbVariance, 0.043),
        (GroundTruthProbMedian, 0.8),
        (GroundTruthProbFirstQuartile, 0.8),
        (GroundTruthProbThirdQuartile, 0.9),
        (GroundTruthProbMin, 0.4),
        (GroundTruthProbMax, 0.9),
    ],
)
def test_compute(
    resource_spec: BinaryClassSpecProtocol,
    resources: BinaryClassificationArtifactResources,
    artifact_class: type[BinaryClassificationScore[NoArtifactHyperparams]],
    expected: float,
) -> None:
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    assert artifact.compute(resources=resources) == pytest.approx(expected)
