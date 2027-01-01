from typing import Any, Dict

from artifact_core.typing import Score

from tests._base.dummy.registries.base import DummyArtifactRegistry
from tests._base.dummy.types.scores import DummyScoreType


class DummyScoreRegistry(DummyArtifactRegistry[DummyScoreType, Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> Dict[str, Dict[str, Any]]:
        return {
            "OFFSET_SCORE": {"offset": 10.0},
            "POWER_SCORE": {"exponent": 2},
            "CUSTOM_SCORE": {"factor": 10.0},
        }
