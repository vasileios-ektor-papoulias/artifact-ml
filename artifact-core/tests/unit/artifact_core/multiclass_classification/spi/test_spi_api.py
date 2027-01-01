def test_public_api_exports() -> None:
    import artifact_core.multiclass_classification.spi as module

    expected_all = [
        "ClassSpecProtocol",
        "MulticlassClassificationArray",
        "MulticlassClassificationArrayCollection",
        "MulticlassClassificationArtifact",
        "MulticlassClassificationPlot",
        "MulticlassClassificationPlotCollection",
        "MulticlassClassificationScore",
        "MulticlassClassificationScoreCollection",
        "MulticlassClassificationArrayCollectionRegistry",
        "MulticlassClassificationArrayRegistry",
        "MulticlassClassificationPlotCollectionRegistry",
        "MulticlassClassificationPlotRegistry",
        "MulticlassClassificationScoreCollectionRegistry",
        "MulticlassClassificationScoreRegistry",
        "MulticlassClassificationArtifactResources",
        "MulticlassClassificationArtifactResourcesBase",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
