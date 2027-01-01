from artifact_torch import spi


def test_spi_api_exports_extension_points() -> None:
    assert set(spi.__all__) == {
        "ArtifactRoutine",
        "ArtifactRoutineData",
        "ArtifactRoutineHyperparams",
        "Experiment",
    }
    assert all(hasattr(spi, name) for name in spi.__all__)
