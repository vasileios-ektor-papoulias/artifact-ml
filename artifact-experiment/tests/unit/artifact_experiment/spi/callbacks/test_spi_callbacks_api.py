import artifact_experiment.spi.callbacks as module


def test_public_api_exports() -> None:
    expected_all = [
        "ArtifactCallback",
        "Callback",
        "CacheCallback",
        "ExportCallback",
        "MetadataExportCallback",
        "TrackingCallback",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
