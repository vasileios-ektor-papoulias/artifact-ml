def test_public_api_exports() -> None:
    import artifact_core.regression as module

    expected_all = [
        "TargetSpec",
        "RegressionEngine",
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
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
