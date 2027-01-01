import pytest
from artifact_core._libs.resource_specs.regression.spec import TargetSpec
from artifact_core.regression._resources import RegressionArtifactResources


@pytest.mark.parametrize("target_name, expected", [(None, "target"), ("MaxHR", "MaxHR")])
def test_build(target_name: str | None, expected: str) -> None:
    resources = RegressionArtifactResources.build(
        true={0: 1.0}, predicted={0: 2.0}, target_name=target_name
    )
    assert resources.true_store.id_to_value == {0: 1.0}
    assert resources.predicted_store.id_to_value == {0: 2.0}
    assert resources.true_store.target_name == expected
    assert resources.predicted_store.target_name == expected


def test_from_spec() -> None:
    target_spec = TargetSpec(target_name="MaxHR")
    resources = RegressionArtifactResources.from_spec(
        target_spec=target_spec, true={0: 1.0}, predicted={0: 2.0}
    )
    assert resources.true_store.target_spec is target_spec
    assert resources.predicted_store.target_spec is target_spec


def test_serialize() -> None:
    resources = RegressionArtifactResources.build(
        true={0: 1.0, "a": 2.0}, predicted={0: 1.5, "b": 3.0}
    )
    assert resources.serialize() == {
        "0": {"true": 1.0, "predicted": 1.5},
        "a": {"true": 2.0, "predicted": None},
        "b": {"true": None, "predicted": 3.0},
    }
