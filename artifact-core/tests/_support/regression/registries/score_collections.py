from typing import Any

from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.regression.registries.base import DummyRegressionRegistry


class DummyRegressionScoreCollectionRegistry(DummyRegressionRegistry[ScoreCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
