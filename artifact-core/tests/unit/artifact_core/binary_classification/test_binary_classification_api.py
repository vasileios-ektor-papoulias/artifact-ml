def test_public_api_exports() -> None:
    import artifact_core.binary_classification as module

    expected_all = [
        "BinaryClassSpec",
        "BinaryClassificationEngine",
        "BinaryClassificationArrayCollectionType",
        "BinaryClassificationArrayType",
        "BinaryClassificationPlotCollectionType",
        "BinaryClassificationPlotType",
        "BinaryClassificationScoreCollectionType",
        "BinaryClassificationScoreType",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
