from typing import Any

from artifact_core.typing import Score

from tests._support.dummy.registries.base import DummyArtifactRegistry


class DummyScoreRegistry(DummyArtifactRegistry[Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {
            "OFFSET_SCORE": {"offset": 10.0},
            "POWER_SCORE": {"exponent": 2},
            "CUSTOM_SCORE": {"factor": 10.0},
        }
