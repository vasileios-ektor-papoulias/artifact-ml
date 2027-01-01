from collections.abc import Mapping
from typing import Any

from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core.table_comparison._config.parsed import CONFIG
from artifact_core.table_comparison._registries.base import TableComparisonArtifactRegistry


class TableComparisonArrayCollectionRegistry(TableComparisonArtifactRegistry[ArrayCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
        return CONFIG.array_collections_config
