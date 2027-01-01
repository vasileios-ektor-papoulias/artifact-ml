from typing import Any, Optional, Type

from artifact_experiment._base.components.callbacks.export import ExportCallback
from artifact_experiment._base.components.plans.artifact import (
    ArtifactPlan,
    ArtifactPlanBuildContext,
)
from artifact_experiment._base.components.resources.artifact import ArtifactCallbackResources
from artifact_experiment._base.components.resources.export import ExportCallbackResources

from tests._base.dummy.factories.callback_factory import DummyCallbackFactory
from tests._base.dummy.resource_spec import DummyResourceSpec
from tests._base.dummy.resources import DummyArtifactResources
from tests._base.dummy.types.array_collections import DummyArrayCollectionType
from tests._base.dummy.types.arrays import DummyArrayType
from tests._base.dummy.types.plot_collections import DummyPlotCollectionType
from tests._base.dummy.types.plots import DummyPlotType
from tests._base.dummy.types.score_collections import DummyScoreCollectionType
from tests._base.dummy.types.scores import DummyScoreType


class DummyPlanBase(
    ArtifactPlan[
        DummyArtifactResources,
        DummyResourceSpec,
        DummyScoreType,
        DummyArrayType,
        DummyPlotType,
        DummyScoreCollectionType,
        DummyArrayCollectionType,
        DummyPlotCollectionType,
        Any,
    ]
):
    @staticmethod
    def _get_callback_factory() -> Type[DummyCallbackFactory]:
        return DummyCallbackFactory

    @classmethod
    def _get_export_callback(
        cls, context: ArtifactPlanBuildContext[DummyResourceSpec]
    ) -> Optional[ExportCallback[ExportCallbackResources[Any]]]:
        return None

    @classmethod
    def _get_export_resources(
        cls, resources: ArtifactCallbackResources[DummyArtifactResources]
    ) -> ExportCallbackResources[Any]:
        return ExportCallbackResources(export_data=resources.artifact_resources)
