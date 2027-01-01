def test_public_api_exports() -> None:
    import artifact_core.regression.hyperparams as module

    expected_all = [
        "AbsoluteErrorQuantilesHyperparams",
        "ResidualStatsHyperparams",
        "TrueValueBinsHyperparams",
        "DescriptiveStatistic",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
