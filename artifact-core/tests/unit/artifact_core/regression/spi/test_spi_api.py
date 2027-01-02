def test_public_api_exports() -> None:
    import artifact_core.regression.spi as module

    expected_all = [
        "TargetSpecProtocol",
        "RegressionArray",
        "RegressionArrayCollection",
        "RegressionArtifact",
        "RegressionPlot",
        "RegressionPlotCollection",
        "RegressionScore",
        "RegressionScoreCollection",
        "RegressionArrayCollectionRegistry",
        "RegressionArrayRegistry",
        "RegressionPlotCollectionRegistry",
        "RegressionPlotRegistry",
        "RegressionScoreCollectionRegistry",
        "RegressionScoreRegistry",
        "RegressionArtifactResources",
        "RegressionArtifactResourcesBase",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
