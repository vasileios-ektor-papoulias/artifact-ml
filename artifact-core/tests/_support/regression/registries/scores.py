from typing import Any

from artifact_core._base.typing.artifact_result import Score

from tests._support.regression.registries.base import DummyRegressionRegistry


class DummyRegressionScoreRegistry(DummyRegressionRegistry[Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {
            "DUMMY_SCORE": {"weight": 1.0},
        }
