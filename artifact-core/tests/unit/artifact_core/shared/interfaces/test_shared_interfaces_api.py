def test_public_api_exports() -> None:
    import artifact_core.shared.interfaces as module

    expected_exports = ["Serializable"]
    for name in expected_exports:
        assert hasattr(module, name), f"{name} not exported"
