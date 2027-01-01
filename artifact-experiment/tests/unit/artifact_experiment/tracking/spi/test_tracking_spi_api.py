import artifact_experiment.tracking.spi as module


def test_public_api_exports() -> None:
    expected_all = [
        "RunAdapter",
        "TrackingClient",
        "ArtifactLogger",
        "BackendLogger",
        "BackendLoggingWorker",
        "ArrayCollectionQueueItem",
        "ArrayQueueItem",
        "FileQueueItem",
        "PlotCollectionQueueItem",
        "PlotQueueItem",
        "ScoreCollectionQueueItem",
        "ScoreQueueItem",
        "TrackingQueueItem",
        "TrackingQueue",
        "TrackingWorker",
        "ArrayCollectionWriter",
        "ArrayWriter",
        "FileWriter",
        "PlotCollectionWriter",
        "PlotWriter",
        "ScoreCollectionWriter",
        "ScoreWriter",
        "TrackingQueueWriter",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
