import pytest
from artifact_core._utils.collections.entity_store import IdentifierType

from tests._support.regression.artifacts.scores.dummy import DummyRegressionScore
from tests._support.regression.hyperparams.scores import DummyRegressionScoreHyperparams
from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.resources import DummyRegressionArtifactResources
from tests._support.regression.stores import make_target_store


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
    artifact = _make_artifact(weight=weight)
    resources = _make_resources(id_to_true=id_to_true, id_to_predicted=id_to_predicted)
    assert artifact.compute(resources=resources) == expected


def test_compute_refuses_different_identifiers() -> None:
    artifact = _make_artifact(weight=1.0)
    resources = _make_resources(id_to_true={0: 1.0, 1: 2.0}, id_to_predicted={0: 1.0})
    with pytest.raises(ValueError):
        artifact.compute(resources=resources)


def _make_artifact(weight: float) -> DummyRegressionScore:
    return DummyRegressionScore(
        resource_spec=DummyTargetSpec(target_name="target"),
        hyperparams=DummyRegressionScoreHyperparams(weight=weight),
    )


def _make_resources(
    id_to_true: dict[IdentifierType, float], id_to_predicted: dict[IdentifierType, float]
) -> DummyRegressionArtifactResources:
    target_spec = DummyTargetSpec(target_name="target")
    return DummyRegressionArtifactResources(
        true_store=make_target_store(target_spec=target_spec, id_to_value=id_to_true),
        predicted_store=make_target_store(target_spec=target_spec, id_to_value=id_to_predicted),
    )
