import artifact_torch.multiclass_classification as module


def test_public_api_exports() -> None:
    expected_all = [
        "HyperparamsOverride",
        "MulticlassClassificationArrayCollections",
        "MulticlassClassificationArrayCollectionType",
        "MulticlassClassificationArrays",
        "MulticlassClassificationArrayType",
        "MulticlassClassificationPlotCollections",
        "MulticlassClassificationPlotCollectionType",
        "MulticlassClassificationPlots",
        "MulticlassClassificationPlotType",
        "MulticlassClassificationScoreCollections",
        "MulticlassClassificationScoreCollectionType",
        "MulticlassClassificationScores",
        "MulticlassClassificationScoreType",
        "ClassSpec",
        "MulticlassClassificationResults",
        "MulticlassClassStore",
        "ClassDistributionStore",
        "MulticlassClassificationPlan",
        "ClassificationParams",
        "MulticlassClassificationExperiment",
        "MulticlassClassifier",
        "MulticlassClassificationRoutine",
        "MulticlassClassificationRoutineData",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
