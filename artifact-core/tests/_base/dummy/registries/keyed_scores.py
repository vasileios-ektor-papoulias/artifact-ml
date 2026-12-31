from typing import Any, Dict

from artifact_core._base.typing.artifact_result import Score

from tests._base.dummy.registries.base import DummyArtifactRegistry
from tests._base.dummy.types.keyed_scores import DummyKeyedScoreType


class DummyKeyedScoreRegistry(DummyArtifactRegistry[DummyKeyedScoreType, Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> Dict[str, Dict[str, Any]]:
        return {
            "OFFSET_SCORE": {"offset": 10.0},
            "STRING_VALUED_SCORE": {"factor": 10.0},
            "CUSTOM_SCORE": {"result": 10.0},
        }
