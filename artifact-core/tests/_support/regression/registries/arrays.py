from typing import Any

from artifact_core._base.typing.artifact_result import Array

from tests._support.regression.registries.base import DummyRegressionRegistry


class DummyRegressionArrayRegistry(DummyRegressionRegistry[Array]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
