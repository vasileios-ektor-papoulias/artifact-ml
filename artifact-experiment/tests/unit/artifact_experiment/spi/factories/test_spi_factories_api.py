import artifact_experiment.spi.factories as module


def test_public_api_exports() -> None:
    expected_all = [
        "ArtifactCallbackFactory",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
