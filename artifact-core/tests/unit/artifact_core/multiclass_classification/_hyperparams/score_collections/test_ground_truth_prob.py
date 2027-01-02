from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.multiclass_classification._hyperparams.score_collections.ground_truth_prob import (  # noqa: E501
    GroundTruthProbStatsHyperparams,
)


def test_build() -> None:
    hyperparams = GroundTruthProbStatsHyperparams.build(
        stat_types=["MEAN", DescriptiveStatistic.Q1]
    )
    assert hyperparams.stat_types == [DescriptiveStatistic.MEAN, DescriptiveStatistic.Q1]
