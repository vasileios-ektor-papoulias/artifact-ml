from typing import Any

from artifact_experiment._base.components.callbacks.export import ExportCallback
from artifact_experiment._base.components.plans.artifact import (
    ArtifactPlan,
    ArtifactPlanBuildContext,
)
from artifact_experiment._base.components.resources.artifact import ArtifactCallbackResources
from artifact_experiment._base.components.resources.export import ExportCallbackResources

from tests._support.dummy.factories.callback_factory import DummyCallbackFactory
from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.resources import DummyArtifactResources


class DummyPlanBase(
    ArtifactPlan[
        DummyArtifactResources,
        DummyResourceSpec,
        Any,
    ]
):
    @staticmethod
    def _get_callback_factory() -> type[DummyCallbackFactory]:
        return DummyCallbackFactory

    @classmethod
    def _get_export_callback(
        cls, context: ArtifactPlanBuildContext[DummyResourceSpec]
    ) -> ExportCallback[ExportCallbackResources[Any]] | None:
        return None

    @classmethod
    def _get_export_resources(
        cls, resources: ArtifactCallbackResources[DummyArtifactResources]
    ) -> ExportCallbackResources[Any]:
        return ExportCallbackResources(export_data=resources.artifact_resources)
