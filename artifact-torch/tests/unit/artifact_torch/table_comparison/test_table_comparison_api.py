import artifact_torch.table_comparison as module


def test_public_api_exports() -> None:
    expected_all = [
        "HyperparamsOverride",
        "TableComparisonArrayCollections",
        "TableComparisonArrayCollectionType",
        "TableComparisonArrays",
        "TableComparisonArrayType",
        "TableComparisonPlotCollections",
        "TableComparisonPlotCollectionType",
        "TableComparisonPlots",
        "TableComparisonPlotType",
        "TableComparisonScoreCollections",
        "TableComparisonScoreCollectionType",
        "TableComparisonScores",
        "TableComparisonScoreType",
        "TabularDataSpec",
        "TableComparisonPlan",
        "GenerationParams",
        "TabularSynthesisExperiment",
        "TableSynthesizer",
        "TableComparisonRoutine",
        "TableComparisonRoutineData",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
