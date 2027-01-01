from importlib.resources import files


def test_package_is_marked_as_typed() -> None:
    assert files("artifact_core").joinpath("py.typed").is_file()
