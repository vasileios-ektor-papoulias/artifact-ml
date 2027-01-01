def test_public_api_exports() -> None:
    import artifact_core.table_comparison as module

    expected_all = [
        "TabularDataSpec",
        "TableComparisonEngine",
        "TableComparisonArrayCollectionType",
        "TableComparisonArrayCollections",
        "TableComparisonArrayType",
        "TableComparisonArrays",
        "TableComparisonPlotCollectionType",
        "TableComparisonPlotCollections",
        "TableComparisonPlotType",
        "TableComparisonPlots",
        "TableComparisonScoreCollectionType",
        "TableComparisonScoreCollections",
        "TableComparisonScoreType",
        "TableComparisonScores",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
