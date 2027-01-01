from typing import Any

import pytest
from artifact_experiment._utils.collections.map_navigator import MapNavigator

DATA = {"run": {"scores": {"loss": 0.5}, "name": "first"}}


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ({"path": "run/scores/loss"}, 0.5),
        ({"path": "run/scores"}, {"loss": 0.5}),
        ({"path": "/run//name/"}, "first"),
        ({"path": "run.name", "separator": "."}, "first"),
        ({"path": ""}, DATA),
        ({"path": "run/missing"}, None),
        ({"path": "run/missing", "default": {}}, {}),
        ({"path": "run/name/deeper", "default": "none"}, "none"),
    ],
)
def test_get_valid(arguments: dict[str, Any], expected: object) -> None:
    assert MapNavigator.get(data=DATA, **arguments) == expected
