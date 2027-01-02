import pytest
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.binary_classification._artifacts.base import BinaryClassificationScoreCollection
from artifact_core.binary_classification._artifacts.score_collections.score_stats_by_stat import (
    NegativeClassScoreStats,
    PositiveClassScoreStats,
    ScoreStats,
)
from artifact_core.binary_classification._hyperparams.score_collections.score_stats_by_stat import (
    ScoreStatsByStatHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources


@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (ScoreStats, {"MEAN": 0.48, "VARIANCE": 0.127, "MIN": 0.1, "MAX": 0.9}),
        (PositiveClassScoreStats, {"MEAN": 0.7, "VARIANCE": 0.07, "MIN": 0.4, "MAX": 0.9}),
        (NegativeClassScoreStats, {"MEAN": 0.15, "VARIANCE": 0.005, "MIN": 0.1, "MAX": 0.2}),
    ],
)
def test_compute(
    resource_spec: BinaryClassSpecProtocol,
    resources: BinaryClassificationArtifactResources,
    artifact_class: type[BinaryClassificationScoreCollection[ScoreStatsByStatHyperparams]],
    expected: dict[str, float],
) -> None:
    hyperparams = ScoreStatsByStatHyperparams(
        stat_types=[DescriptiveStatistic[name] for name in expected]
    )
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=hyperparams)
    result = artifact.compute(resources=resources)
    assert result == pytest.approx(expected)
