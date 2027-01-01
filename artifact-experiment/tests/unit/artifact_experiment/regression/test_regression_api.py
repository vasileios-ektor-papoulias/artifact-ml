import artifact_experiment.regression as module


def test_public_api_exports() -> None:
    expected_all = [
        "HyperparamsOverride",
        "RegressionArrayCollectionType",
        "RegressionArrayCollections",
        "RegressionArrayType",
        "RegressionArrays",
        "RegressionPlotCollectionType",
        "RegressionPlotCollections",
        "RegressionPlotType",
        "RegressionPlots",
        "RegressionScoreCollectionType",
        "RegressionScoreCollections",
        "RegressionScoreType",
        "RegressionScores",
        "TargetSpec",
        "RegressionPlan",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
