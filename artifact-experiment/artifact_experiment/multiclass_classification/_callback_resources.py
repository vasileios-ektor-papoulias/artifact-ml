from collections.abc import Mapping
from typing import Self, TypeVar

from artifact_core.multiclass_classification.collections import (
    MulticlassClassificationResults,
    MulticlassClassStore,
)
from artifact_core.multiclass_classification.spi import (
    ClassSpecProtocol,
    MulticlassClassificationArtifactResources,
)
from artifact_core.typing import ClassDistribution, IdentifierType

from artifact_experiment._domains.classification.callback_resources import (
    ClassificationCallbackResources,
)

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class MulticlassClassificationCallbackResources(
    ClassificationCallbackResources[MulticlassClassificationArtifactResources]
):
    @classmethod
    def build(
        cls,
        class_names: list[str],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
    ) -> Self:
        artifact_resources = MulticlassClassificationArtifactResources.build(
            class_names=class_names,
            true=true,
            predicted=predicted,
            probs=probs,
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources

    @classmethod
    def from_spec(
        cls,
        class_spec: ClassSpecProtocol,
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
    ) -> Self:
        artifact_resources = MulticlassClassificationArtifactResources.from_spec(
            class_spec=class_spec, true=true, predicted=predicted, probs=probs
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources

    @classmethod
    def from_stores(
        cls,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> Self:
        artifact_resources = MulticlassClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources
