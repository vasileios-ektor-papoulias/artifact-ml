from typing import Any

from artifact_core.typing import ScoreCollection

from tests._support.dummy.registries.base import DummyArtifactRegistry


class DummyScoreCollectionRegistry(DummyArtifactRegistry[ScoreCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
