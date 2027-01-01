from abc import abstractmethod
from collections.abc import Mapping
from typing import TypeVar

from artifact_core.regression import (
    RegressionArrayCollectionType,
    RegressionArrayType,
    RegressionPlotCollectionType,
    RegressionPlotType,
    RegressionScoreCollectionType,
    RegressionScoreType,
)
from artifact_core.regression.spi import (
    RegressionArtifactResources,
    TargetSpecProtocol,
)
from artifact_core.typing import IdentifierType

from artifact_experiment._base.components.callbacks.export import ExportCallback
from artifact_experiment._base.components.factories.artifact import ArtifactCallbackFactory
from artifact_experiment._base.components.plans.artifact import (
    ArtifactPlan,
    ArtifactPlanBuildContext,
)
from artifact_experiment._base.components.resources.artifact import ArtifactCallbackResources
from artifact_experiment._base.components.resources.export import ExportCallbackResources
from artifact_experiment._base.primitives.data_split import DataSplit
from artifact_experiment._base.typing.metadata import Metadata
from artifact_experiment._impl.callbacks.regression_export import RegressionExportCallback
from artifact_experiment.regression._callback_factory import RegressionCallbackFactory

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class RegressionPlan(
    ArtifactPlan[
        RegressionArtifactResources,
        TargetSpecProtocol,
        Metadata,
    ]
):
    @staticmethod
    @abstractmethod
    def _get_score_types() -> list[RegressionScoreType]: ...

    @staticmethod
    @abstractmethod
    def _get_array_types() -> list[RegressionArrayType]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_types() -> list[RegressionPlotType]: ...

    @staticmethod
    @abstractmethod
    def _get_score_collection_types() -> list[RegressionScoreCollectionType]: ...

    @staticmethod
    @abstractmethod
    def _get_array_collection_types() -> list[RegressionArrayCollectionType]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_collection_types() -> list[RegressionPlotCollectionType]: ...

    def execute_regression_evaluation(
        self,
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        data_split: DataSplit | None = None,
    ):
        artifact_resources = RegressionArtifactResources.from_spec(
            target_spec=self._context.resource_spec, true=true, predicted=predicted
        )
        super().execute_artifacts(resources=artifact_resources, data_split=data_split)

    @staticmethod
    def _get_callback_factory() -> type[
        ArtifactCallbackFactory[RegressionArtifactResources, TargetSpecProtocol]
    ]:
        return RegressionCallbackFactory

    @classmethod
    def _get_export_callback(
        cls, context: ArtifactPlanBuildContext[TargetSpecProtocol]
    ) -> ExportCallback[ExportCallbackResources[Metadata]] | None:
        if context.file_writer is not None:
            return RegressionExportCallback(writer=context.file_writer)
        return None

    @classmethod
    def _get_export_resources(
        cls, resources: ArtifactCallbackResources[RegressionArtifactResources]
    ) -> ExportCallbackResources[Metadata]:
        dict_artifact_resources = resources.artifact_resources.serialize()
        export_resources = ExportCallbackResources(
            export_data=dict_artifact_resources, data_split=resources.data_split
        )
        return export_resources
