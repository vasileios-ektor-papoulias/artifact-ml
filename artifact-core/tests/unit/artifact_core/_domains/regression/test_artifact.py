import pytest
from artifact_core._utils.collections.entity_store import IdentifierType

from tests._support.regression.factories import make_artifact, make_resources


@pytest.mark.parametrize(
    "weight, id_to_true, id_to_predicted, expected",
    [
        (1.0, {0: 1.0, 1: 2.0}, {0: 1.0, 1: 2.0}, 0.0),
        (1.0, {0: 1.0, 1: 2.0}, {0: 1.5, 1: 2.0}, 0.5),
        (2.0, {0: 1.0, 1: 2.0}, {0: 1.5, 1: 1.0}, 3.0),
    ],
)
def test_compute(
    weight: float,
    id_to_true: dict[IdentifierType, float],
    id_to_predicted: dict[IdentifierType, float],
    expected: float,
) -> None:
    artifact = make_artifact(weight=weight)
    resources = make_resources(id_to_true=id_to_true, id_to_predicted=id_to_predicted)
    assert artifact.compute(resources=resources) == expected


def test_compute_refuses_different_identifiers() -> None:
    artifact = make_artifact(weight=1.0)
    resources = make_resources(id_to_true={0: 1.0, 1: 2.0}, id_to_predicted={0: 1.0})
    with pytest.raises(ValueError):
        artifact.compute(resources=resources)
