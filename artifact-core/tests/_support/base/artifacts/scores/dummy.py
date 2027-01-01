from tests._support.base.artifacts.base import DummyArtifact
from tests._support.base.hyperparams.scores import DummyScoreHyperparams
from tests._support.base.registries.scores import (
    AlternativeDummyScoreRegistry,
    DummyScoreRegistry,
    InvalidParamDummyScoreRegistry,
    MissingParamDummyScoreRegistry,
)
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.scores import DummyScores


@InvalidParamDummyScoreRegistry.register_artifact(artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT)
@MissingParamDummyScoreRegistry.register_artifact(artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT)
@AlternativeDummyScoreRegistry.register_artifact(artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT)
@DummyScoreRegistry.register_artifact(artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT)
class DummyScoreArtifact(DummyArtifact[DummyScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        result = resources.x
        if self._hyperparams.adjust_scale:
            result = result * self._resource_spec.scale
        return result
