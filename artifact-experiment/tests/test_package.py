from importlib.resources import files

import pytest


@pytest.mark.unit
def test_package_is_marked_as_typed():
    assert files("artifact_experiment").joinpath("py.typed").is_file()
