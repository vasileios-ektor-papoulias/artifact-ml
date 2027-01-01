import artifact_experiment.binary_classification as module


def test_public_api_exports() -> None:
    expected_all = [
        "HyperparamsOverride",
        "BinaryClassificationArrayCollectionType",
        "BinaryClassificationArrayCollections",
        "BinaryClassificationArrayType",
        "BinaryClassificationArrays",
        "BinaryClassificationPlotCollectionType",
        "BinaryClassificationPlotCollections",
        "BinaryClassificationPlotType",
        "BinaryClassificationPlots",
        "BinaryClassificationScoreCollectionType",
        "BinaryClassificationScoreCollections",
        "BinaryClassificationScoreType",
        "BinaryClassificationScores",
        "BinaryClassSpec",
        "BinaryClassificationPlan",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
