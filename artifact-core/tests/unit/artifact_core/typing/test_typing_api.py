def test_public_api_exports() -> None:
    import artifact_core.typing as module

    expected_all = [
        "Array",
        "ArrayCollection",
        "ArtifactResult",
        "Plot",
        "PlotCollection",
        "Score",
        "ScoreCollection",
        "ClassDistribution",
        "IdentifierType",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
