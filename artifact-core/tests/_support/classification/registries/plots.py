from typing import Any

from artifact_core._base.typing.artifact_result import Plot

from tests._support.classification.registries.base import DummyClassificationRegistry
from tests._support.classification.types.plots import DummyClassificationPlotType


class DummyClassificationPlotRegistry(
    DummyClassificationRegistry[DummyClassificationPlotType, Plot]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
