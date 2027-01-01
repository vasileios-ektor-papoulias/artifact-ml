import artifact_torch.binary_classification as module


def test_public_api_exports() -> None:
    expected_all = [
        "HyperparamsOverride",
        "BinaryClassificationArrayCollections",
        "BinaryClassificationArrayCollectionType",
        "BinaryClassificationArrays",
        "BinaryClassificationArrayType",
        "BinaryClassificationPlotCollections",
        "BinaryClassificationPlotCollectionType",
        "BinaryClassificationPlots",
        "BinaryClassificationPlotType",
        "BinaryClassificationScoreCollections",
        "BinaryClassificationScoreCollectionType",
        "BinaryClassificationScores",
        "BinaryClassificationScoreType",
        "BinaryClassSpec",
        "BinaryClassificationResults",
        "BinaryClassStore",
        "BinaryDistributionStore",
        "BinaryClassificationPlan",
        "ClassificationParams",
        "BinaryClassificationExperiment",
        "BinaryClassifier",
        "BinaryClassificationRoutine",
        "BinaryClassificationRoutineData",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
