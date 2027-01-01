import artifact_experiment.multiclass_classification as module


def test_public_api_exports() -> None:
    expected_all = [
        "HyperparamsOverride",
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
        "ClassSpec",
        "MulticlassClassificationPlan",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
