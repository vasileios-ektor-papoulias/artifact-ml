import pytest


@pytest.mark.unit
def test_public_api_exports():
    import artifact_core.table_comparison.hyperparams as module

    expected_all = [
        "CorrelationDistanceScoreHyperparams",
        "MeanJSDistanceScoreHyperparams",
        "CorrelationHeatmapJuxtapositionPlotHyperparams",
        "PCAJuxtapositionPlotHyperparams",
        "TSNEJuxtapositionPlotHyperparams",
        "TruncatedSVDJuxtapositionPlotHyperparams",
        "JSDistanceScoresHyperparams",
        "CorrelationHeatmapsHyperparams",
        "CategoricalAssociationType",
        "ContinuousAssociationType",
        "VectorDistanceMetric",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
