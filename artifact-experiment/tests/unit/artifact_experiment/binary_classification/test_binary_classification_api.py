import artifact_experiment.binary_classification as module


def test_public_api_exports() -> None:
    expected_all = [
        "BinaryClassificationArrayCollectionType",
        "BinaryClassificationArrayType",
        "BinaryClassificationPlotCollectionType",
        "BinaryClassificationPlotType",
        "BinaryClassificationScoreCollectionType",
        "BinaryClassificationScoreType",
        "BinaryClassSpec",
        "BinaryClassificationPlan",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
