import pytest

from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.resources import DummyRegressionArtifactResources
from tests._support.regression.stores import make_target_store


def test_serialize() -> None:
    target_spec = DummyTargetSpec(target_name="target")
    resources = DummyRegressionArtifactResources(
        true_store=make_target_store(target_spec=target_spec, id_to_value={0: 1.0, 1: 2.0}),
        predicted_store=make_target_store(target_spec=target_spec, id_to_value={0: 1.5}),
    )
    assert resources.serialize() == {
        "0": {"true": 1.0, "predicted": 1.5},
        "1": {"true": 2.0, "predicted": None},
    }


def test_serialize_raises_on_identifiers_written_alike() -> None:
    target_spec = DummyTargetSpec(target_name="target")
    store = make_target_store(target_spec=target_spec, id_to_value={1: 1.0, "1": 2.0})
    resources = DummyRegressionArtifactResources(true_store=store, predicted_store=store)
    with pytest.raises(ValueError, match="^Identifiers 1 and '1' are both written as '1'"):
        resources.serialize()
