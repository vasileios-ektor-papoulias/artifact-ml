from typing import Any

from artifact_core._base.typing.artifact_result import Score

from tests._support.base.registries.base import DummyArtifactRegistry
from tests._support.base.types.keyed_scores import DummyKeyedScoreType


class DummyKeyedScoreRegistry(DummyArtifactRegistry[DummyKeyedScoreType, Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {
            "OFFSET_SCORE": {"offset": 10.0},
            "STRING_VALUED_SCORE": {"factor": 10.0},
            "CUSTOM_SCORE": {"result": 10.0},
        }
