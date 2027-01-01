import artifact_experiment.table_comparison as module


def test_public_api_exports() -> None:
    expected_all = [
        "TableComparisonArrayCollectionType",
        "TableComparisonArrayType",
        "TableComparisonPlotCollectionType",
        "TableComparisonPlotType",
        "TableComparisonScoreCollectionType",
        "TableComparisonScoreType",
        "TabularDataSpec",
        "TableComparisonPlan",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
