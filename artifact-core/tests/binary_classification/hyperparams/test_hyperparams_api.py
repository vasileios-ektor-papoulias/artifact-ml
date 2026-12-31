import pytest


@pytest.mark.unit
def test_public_api_exports():
    import artifact_core.binary_classification.hyperparams as module

    expected_all = [
        "ConfusionMatrixHyperparams",
        "ConfusionMatrixPlotHyperparams",
        "BinaryPredictionScoresHyperparams",
        "GroundTruthProbStatsHyperparams",
        "NormalizedConfusionCountsHyperparams",
        "ScoreStatsBySplitHyperparams",
        "ScoreStatsByStatHyperparams",
        "ThresholdVariationScoresHyperparams",
        "ConfusionMatrixCollectionHyperparams",
        "ConfusionMatrixPlotCollectionHyperparams",
        "ScoreDistributionPlotsHyperparams",
        "ThresholdVariationCurvesHyperparams",
        "BinaryPredictionMetric",
        "BinarySampleSplit",
        "ConfusionMatrixNormalizationStrategy",
        "DescriptiveStatistic",
        "ThresholdVariationCurveType",
        "ThresholdVariationMetric",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
