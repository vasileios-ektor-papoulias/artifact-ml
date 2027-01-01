import artifact_torch.regression as module


def test_public_api_exports() -> None:
    expected_all = [
        "HyperparamsOverride",
        "RegressionArrayCollections",
        "RegressionArrayCollectionType",
        "RegressionArrays",
        "RegressionArrayType",
        "RegressionPlotCollections",
        "RegressionPlotCollectionType",
        "RegressionPlots",
        "RegressionPlotType",
        "RegressionScoreCollections",
        "RegressionScoreCollectionType",
        "RegressionScores",
        "RegressionScoreType",
        "TargetSpec",
        "TargetStore",
        "RegressionPlan",
        "RegressionParams",
        "RegressionExperiment",
        "Regressor",
        "RegressionRoutine",
        "RegressionRoutineData",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
