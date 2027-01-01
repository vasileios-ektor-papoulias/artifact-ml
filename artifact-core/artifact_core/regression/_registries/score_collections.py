from collections.abc import Mapping
from typing import Any

from artifact_core._base.typing.artifact_result import ScoreCollection
from artifact_core.regression._config.parsed import CONFIG
from artifact_core.regression._registries.base import RegressionArtifactRegistry


class RegressionScoreCollectionRegistry(RegressionArtifactRegistry[ScoreCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
        return CONFIG.score_collections_config
