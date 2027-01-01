def test_public_api_exports() -> None:
    import artifact_core.regression.collections as module

    expected_all = [
        "TargetStore",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
