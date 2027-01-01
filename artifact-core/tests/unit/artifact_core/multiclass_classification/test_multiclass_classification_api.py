def test_public_api_exports() -> None:
    import artifact_core.multiclass_classification as module

    expected_all = [
        "ClassSpec",
        "MulticlassClassificationEngine",
        "MulticlassClassificationArrayCollectionType",
        "MulticlassClassificationArrayCollections",
        "MulticlassClassificationArrayType",
        "MulticlassClassificationArrays",
        "MulticlassClassificationPlotCollectionType",
        "MulticlassClassificationPlotCollections",
        "MulticlassClassificationPlotType",
        "MulticlassClassificationPlots",
        "MulticlassClassificationScoreCollectionType",
        "MulticlassClassificationScoreCollections",
        "MulticlassClassificationScoreType",
        "MulticlassClassificationScores",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
