from typing import Any

from artifact_core._base.typing.artifact_result import Score

from tests._support.classification.registries.base import DummyClassificationRegistry


class DummyClassificationScoreRegistry(DummyClassificationRegistry[Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {
            "DUMMY_SCORE": {"weight": 1.0},
        }
