import pytest
from artifact_core._libs.resource_specs.regression.spec import TargetSpec


@pytest.mark.parametrize("target_name, expected", [(None, "target"), ("MaxHR", "MaxHR")])
def test_init(target_name: str | None, expected: str) -> None:
    assert TargetSpec(target_name=target_name).target_name == expected


@pytest.mark.parametrize(
    "other, expected",
    [(TargetSpec(target_name="MaxHR"), True), (TargetSpec(target_name="Age"), False), ("x", False)],
)
def test_equality(other: object, expected: bool) -> None:
    assert (TargetSpec(target_name="MaxHR") == other) == expected


def test_serialization_roundtrip() -> None:
    spec = TargetSpec(target_name="MaxHR")
    assert spec.to_dict() == {"target_name": "MaxHR"}
    assert TargetSpec.deserialize(json_str=spec.serialize()) == spec


def test_from_dict_raises() -> None:
    with pytest.raises(KeyError, match="target_name"):
        TargetSpec.from_dict(data={})


def test_repr() -> None:
    assert repr(TargetSpec(target_name="MaxHR")) == "TargetSpec(target_name='MaxHR')"
