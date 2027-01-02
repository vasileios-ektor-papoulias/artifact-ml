from artifact_core._utils.collections.entity_store import IdentifierType

from tests._support.regression.artifacts.scores.dummy import DummyRegressionScore
from tests._support.regression.hyperparams.scores import DummyRegressionScoreHyperparams
from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.resources import DummyRegressionArtifactResources
from tests._support.regression.stores import make_target_store


def make_artifact(weight: float) -> DummyRegressionScore:
    return DummyRegressionScore(
        resource_spec=DummyTargetSpec(target_name="target"),
        hyperparams=DummyRegressionScoreHyperparams(weight=weight),
    )


def make_resources(
    id_to_true: dict[IdentifierType, float], id_to_predicted: dict[IdentifierType, float]
) -> DummyRegressionArtifactResources:
    target_spec = DummyTargetSpec(target_name="target")
    return DummyRegressionArtifactResources(
        true_store=make_target_store(target_spec=target_spec, id_to_value=id_to_true),
        predicted_store=make_target_store(target_spec=target_spec, id_to_value=id_to_predicted),
    )
