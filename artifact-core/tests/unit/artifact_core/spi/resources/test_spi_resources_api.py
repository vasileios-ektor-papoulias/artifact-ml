def test_public_api_exports() -> None:
    import artifact_core.spi.resources as module

    expected_all = [
        "NO_RESOURCE_SPEC",
        "NoResourceSpec",
        "ResourceSpecProtocol",
        "ArtifactResources",
        "ClassificationArtifactResources",
        "DatasetComparisonArtifactResources",
        "GenericRegressionArtifactResources",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
