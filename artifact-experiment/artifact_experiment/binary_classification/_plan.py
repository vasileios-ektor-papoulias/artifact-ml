from abc import abstractmethod
from collections.abc import Mapping
from typing import TypeVar

from artifact_core.binary_classification import (
    BinaryClassificationArrayCollectionType,
    BinaryClassificationArrayType,
    BinaryClassificationPlotCollectionType,
    BinaryClassificationPlotType,
    BinaryClassificationScoreCollectionType,
    BinaryClassificationScoreType,
)
from artifact_core.binary_classification.spi import (
    BinaryClassificationArtifactResources,
    BinaryClassificationArtifactResourcesBase,
    BinaryClassSpecProtocol,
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
from artifact_experiment._impl.callbacks.classification_export import ClassificationExportCallback
from artifact_experiment.binary_classification._callback_factory import (
    BinaryClassificationCallbackFactory,
)

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class BinaryClassificationPlan(
    ArtifactPlan[
        BinaryClassificationArtifactResourcesBase,
        BinaryClassSpecProtocol,
        Metadata,
    ]
):
    @staticmethod
    @abstractmethod
    def _get_score_types() -> list[BinaryClassificationScoreType]: ...

    @staticmethod
    @abstractmethod
    def _get_array_types() -> list[BinaryClassificationArrayType]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_types() -> list[BinaryClassificationPlotType]: ...

    @staticmethod
    @abstractmethod
    def _get_score_collection_types() -> list[BinaryClassificationScoreCollectionType]: ...

    @staticmethod
    @abstractmethod
    def _get_array_collection_types() -> list[BinaryClassificationArrayCollectionType]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_collection_types() -> list[BinaryClassificationPlotCollectionType]: ...

    def execute_classifier_evaluation(
        self,
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
        data_split: DataSplit | None = None,
    ):
        artifact_resources = BinaryClassificationArtifactResources.from_spec(
            class_spec=self._context.resource_spec,
            true=true,
            predicted=predicted,
            probs_pos=probs_pos,
        )
        super().execute_artifacts(resources=artifact_resources, data_split=data_split)

    @staticmethod
    def _get_callback_factory() -> type[
        ArtifactCallbackFactory[BinaryClassificationArtifactResourcesBase, BinaryClassSpecProtocol]
    ]:
        return BinaryClassificationCallbackFactory

    @classmethod
    def _get_export_callback(
        cls, context: ArtifactPlanBuildContext[BinaryClassSpecProtocol]
    ) -> ExportCallback[ExportCallbackResources[Metadata]] | None:
        if context.file_writer is not None:
            return ClassificationExportCallback(writer=context.file_writer)
        return None

    @classmethod
    def _get_export_resources(
        cls, resources: ArtifactCallbackResources[BinaryClassificationArtifactResourcesBase]
    ) -> ExportCallbackResources[Metadata]:
        dict_artifact_resources = resources.artifact_resources.serialize()
        export_resources = ExportCallbackResources(
            export_data=dict_artifact_resources, data_split=resources.data_split
        )
        return export_resources
