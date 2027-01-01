import pytest
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.binary_classification._artifacts.base import BinaryClassificationScoreCollection
from artifact_core.binary_classification._artifacts.score_collections.score_stats_by_split import (
    ScoreFirstQuartiles,
    ScoreMaxima,
    ScoreMeans,
    ScoreMedians,
    ScoreMinima,
    ScoreStds,
    ScoreThirdQuartiles,
    ScoreVariances,
)
from artifact_core.binary_classification._artifacts.score_collections.score_stats_by_stat import (
    NegativeClassScoreStats,
    PositiveClassScoreStats,
    ScoreStats,
)
from artifact_core.binary_classification._hyperparams.score_collections import (
    ScoreStatsBySplitHyperparams,
    ScoreStatsByStatHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources


@pytest.mark.unit
@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (ScoreMeans, {"ALL": 0.48, "POSITIVE": 0.7, "NEGATIVE": 0.15}),
        (ScoreStds, {"ALL": 0.127**0.5, "POSITIVE": 0.07**0.5, "NEGATIVE": 0.005**0.5}),
        (ScoreVariances, {"ALL": 0.127, "POSITIVE": 0.07, "NEGATIVE": 0.005}),
        (ScoreMedians, {"ALL": 0.4, "POSITIVE": 0.8, "NEGATIVE": 0.15}),
        (ScoreFirstQuartiles, {"ALL": 0.2, "POSITIVE": 0.6, "NEGATIVE": 0.125}),
        (ScoreThirdQuartiles, {"ALL": 0.8, "POSITIVE": 0.85, "NEGATIVE": 0.175}),
        (ScoreMinima, {"ALL": 0.1, "POSITIVE": 0.4, "NEGATIVE": 0.1}),
        (ScoreMaxima, {"ALL": 0.9, "POSITIVE": 0.9, "NEGATIVE": 0.2}),
    ],
)
def test_compute_by_split(
    resource_spec: BinaryClassSpecProtocol,
    resources: BinaryClassificationArtifactResources,
    artifact_class: type[BinaryClassificationScoreCollection[ScoreStatsBySplitHyperparams]],
    expected: dict[str, float],
):
    hyperparams = ScoreStatsBySplitHyperparams(split_types=list(BinarySampleSplit))
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=hyperparams)
    result = artifact.compute(resources=resources)
    assert result == pytest.approx(expected)


@pytest.mark.unit
@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (ScoreStats, {"MEAN": 0.48, "VARIANCE": 0.127, "MIN": 0.1, "MAX": 0.9}),
        (PositiveClassScoreStats, {"MEAN": 0.7, "VARIANCE": 0.07, "MIN": 0.4, "MAX": 0.9}),
        (NegativeClassScoreStats, {"MEAN": 0.15, "VARIANCE": 0.005, "MIN": 0.1, "MAX": 0.2}),
    ],
)
def test_compute_by_stat(
    resource_spec: BinaryClassSpecProtocol,
    resources: BinaryClassificationArtifactResources,
    artifact_class: type[BinaryClassificationScoreCollection[ScoreStatsByStatHyperparams]],
    expected: dict[str, float],
):
    hyperparams = ScoreStatsByStatHyperparams(
        stat_types=[DescriptiveStatistic[name] for name in expected]
    )
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=hyperparams)
    result = artifact.compute(resources=resources)
    assert result == pytest.approx(expected)
