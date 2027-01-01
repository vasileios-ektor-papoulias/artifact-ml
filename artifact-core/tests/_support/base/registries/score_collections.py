from typing import Any

from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.base.registries.base import DummyArtifactRegistry


class DummyScoreCollectionRegistry(DummyArtifactRegistry[ScoreCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
