import pytest
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.binary_classification._artifacts.score_collections.ground_truth_prob import (
    GroundTruthProbStats,
)
from artifact_core.binary_classification._hyperparams.score_collections.ground_truth_prob import (
    GroundTruthProbStatsHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources


def test_compute(
    resource_spec: BinaryClassSpecProtocol, resources: BinaryClassificationArtifactResources
) -> None:
    hyperparams = GroundTruthProbStatsHyperparams(
        stat_types=[DescriptiveStatistic.MEAN, DescriptiveStatistic.MIN]
    )
    artifact = GroundTruthProbStats(resource_spec=resource_spec, hyperparams=hyperparams)
    result = artifact.compute(resources=resources)
    assert result == pytest.approx({"mean": 0.76, "min": 0.4})
