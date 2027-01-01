from collections.abc import Mapping
from typing import Any

from artifact_core._base.typing.artifact_result import Array
from artifact_core.table_comparison._config.parsed import CONFIG
from artifact_core.table_comparison._registries.base import TableComparisonArtifactRegistry


class TableComparisonArrayRegistry(TableComparisonArtifactRegistry[Array]):
    @classmethod
    def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
        return CONFIG.arrays_config
