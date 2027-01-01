from abc import abstractmethod
from collections.abc import Mapping
from typing import TypeVar

from artifact_core.multiclass_classification import (
    MulticlassClassificationArrayCollectionType,
    MulticlassClassificationArrayType,
    MulticlassClassificationPlotCollectionType,
    MulticlassClassificationPlotType,
    MulticlassClassificationScoreCollectionType,
    MulticlassClassificationScoreType,
)
from artifact_core.multiclass_classification.spi import (
    ClassSpecProtocol,
    MulticlassClassificationArtifactResources,
    MulticlassClassificationArtifactResourcesBase,
)
from artifact_core.typing import ClassDistribution, IdentifierType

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
from artifact_experiment._impl.callbacks.classification_export import ClassificationExportCallback
from artifact_experiment.multiclass_classification._callback_factory import (
    MulticlassClassificationCallbackFactory,
)

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class MulticlassClassificationPlan(
    ArtifactPlan[
        MulticlassClassificationArtifactResourcesBase,
        ClassSpecProtocol,
        Metadata,
    ]
):
    @staticmethod
    @abstractmethod
    def _get_score_types() -> list[MulticlassClassificationScoreType]: ...

    @staticmethod
    @abstractmethod
    def _get_array_types() -> list[MulticlassClassificationArrayType]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_types() -> list[MulticlassClassificationPlotType]: ...

    @staticmethod
    @abstractmethod
    def _get_score_collection_types() -> list[MulticlassClassificationScoreCollectionType]: ...

    @staticmethod
    @abstractmethod
    def _get_array_collection_types() -> list[MulticlassClassificationArrayCollectionType]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_collection_types() -> list[MulticlassClassificationPlotCollectionType]: ...

    def execute_classifier_evaluation(
        self,
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        data_split: DataSplit | None = None,
    ):
        artifact_resources = MulticlassClassificationArtifactResources.from_spec(
            class_spec=self._context.resource_spec,
            true=true,
            predicted=predicted,
            probs=probs,
        )
        super().execute_artifacts(resources=artifact_resources, data_split=data_split)

    @staticmethod
    def _get_callback_factory() -> type[
        ArtifactCallbackFactory[MulticlassClassificationArtifactResourcesBase, ClassSpecProtocol]
    ]:
        return MulticlassClassificationCallbackFactory

    @classmethod
    def _get_export_callback(
        cls, context: ArtifactPlanBuildContext[ClassSpecProtocol]
    ) -> ExportCallback[ExportCallbackResources[Metadata]] | None:
        if context.file_writer is not None:
            return ClassificationExportCallback(writer=context.file_writer)
        return None

    @classmethod
    def _get_export_resources(
        cls, resources: ArtifactCallbackResources[MulticlassClassificationArtifactResourcesBase]
    ) -> ExportCallbackResources[Metadata]:
        dict_artifact_resources = resources.artifact_resources.serialize()
        export_resources = ExportCallbackResources(
            export_data=dict_artifact_resources, data_split=resources.data_split
        )
        return export_resources
