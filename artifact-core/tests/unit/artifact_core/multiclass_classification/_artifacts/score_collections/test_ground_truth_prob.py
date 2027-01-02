import pytest
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.multiclass_classification._artifacts.score_collections.ground_truth_prob import (
    GroundTruthProbStats,
)
from artifact_core.multiclass_classification._hyperparams.score_collections.ground_truth_prob import (  # noqa: E501
    GroundTruthProbStatsHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


def test_compute(
    resource_spec: ClassSpecProtocol, resources: MulticlassClassificationArtifactResources
) -> None:
    artifact = GroundTruthProbStats(
        resource_spec=resource_spec,
        hyperparams=GroundTruthProbStatsHyperparams(
            stat_types=[DescriptiveStatistic.MAX, DescriptiveStatistic.MEAN]
        ),
    )
    assert artifact.compute(resources=resources) == pytest.approx({"max": 0.7, "mean": 0.425})
