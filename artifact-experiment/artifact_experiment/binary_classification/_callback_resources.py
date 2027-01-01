from collections.abc import Mapping
from typing import Self

from artifact_core.binary_classification.collections import (
    BinaryClassificationResults,
    BinaryClassStore,
)
from artifact_core.binary_classification.spi import (
    BinaryClassificationArtifactResources,
    BinaryClassSpecProtocol,
)
from artifact_core.typing import IdentifierType

from artifact_experiment._domains.classification.callback_resources import (
    ClassificationCallbackResources,
)


class BinaryClassificationCallbackResources(
    ClassificationCallbackResources[BinaryClassificationArtifactResources]
):
    @classmethod
    def build(
        cls,
        class_names: list[str],
        positive_class: str,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Mapping[IdentifierType, float] | None = None,
    ) -> Self:
        artifact_resources = BinaryClassificationArtifactResources.build(
            class_names=class_names,
            positive_class=positive_class,
            true=true,
            predicted=predicted,
            probs_pos=probs_pos,
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources

    @classmethod
    def from_spec(
        cls,
        class_spec: BinaryClassSpecProtocol,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Mapping[IdentifierType, float] | None = None,
    ) -> Self:
        artifact_resources = BinaryClassificationArtifactResources.from_spec(
            class_spec=class_spec, true=true, predicted=predicted, probs_pos=probs_pos
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources

    @classmethod
    def from_stores(
        cls,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Self:
        artifact_resources = BinaryClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources
