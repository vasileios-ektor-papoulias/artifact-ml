def test_public_api_exports() -> None:
    import artifact_core.table_comparison as module

    expected_all = [
        "TabularDataSpec",
        "TableComparisonEngine",
        "TableComparisonArrayCollectionType",
        "TableComparisonArrayType",
        "TableComparisonPlotCollectionType",
        "TableComparisonPlotType",
        "TableComparisonScoreCollectionType",
        "TableComparisonScoreType",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
