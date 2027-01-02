from collections.abc import Mapping

from artifact_core._utils.collections.entity_store import IdentifierType

from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.resources import DummyTargetStore


def make_target_store(
    target_spec: DummyTargetSpec, id_to_value: Mapping[IdentifierType, float]
) -> DummyTargetStore:
    return DummyTargetStore(target_spec=target_spec, id_to_value=id_to_value)
