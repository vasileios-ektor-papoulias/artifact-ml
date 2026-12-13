import pytest


@pytest.mark.unit
def test_public_api_exports():
    import artifact_experiment.tracking as module

    expected_all = [
        "DataSplit",
        "File",
        "TrackingClient",
        "ClearMLTrackingClient",
        "FilesystemTrackingClient",
        "InMemoryTrackingClient",
        "MlflowTrackingClient",
        "NeptuneTrackingClient",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    assert set(expected_all) <= set(dir(module))
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"


@pytest.mark.unit
def test_tracking_client_is_spi_base():
    from artifact_experiment.tracking import TrackingClient
    from artifact_experiment.tracking.spi import TrackingClient as SpiTrackingClient

    assert TrackingClient is SpiTrackingClient
