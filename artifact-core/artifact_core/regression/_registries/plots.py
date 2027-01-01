from collections.abc import Mapping
from typing import Any

from artifact_core._base.typing.artifact_result import Plot
from artifact_core.regression._config.parsed import CONFIG
from artifact_core.regression._registries.base import RegressionArtifactRegistry


class RegressionPlotRegistry(RegressionArtifactRegistry[Plot]):
    @classmethod
    def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
        return CONFIG.plots_config
