from collections.abc import Mapping, Sequence
from typing import Self, TypeVar

from artifact_core._domains.classification.resources import (
    ClassificationArtifactResources,
    ClassificationRecord,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resource_specs.binary_classification.spec import BinaryClassSpec
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core._utils.collections.entity_store import IdentifierType

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)

BinaryClassificationArtifactResourcesBase = ClassificationArtifactResources[
    BinaryClassStore, BinaryClassificationResults
]


class BinaryClassificationRecord(ClassificationRecord):
    prob_pos: float | None


class BinaryClassificationArtifactResources(BinaryClassificationArtifactResourcesBase):
    @classmethod
    def build(
        cls,
        class_names: Sequence[str],
        positive_class: str,
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
        label_name: str | None = None,
    ) -> Self:
        class_spec = BinaryClassSpec(
            class_names=class_names, positive_class=positive_class, label_name=label_name
        )
        resources = cls.from_spec(
            class_spec=class_spec, true=true, predicted=predicted, probs_pos=probs_pos
        )
        return resources

    @classmethod
    def from_spec(
        cls,
        class_spec: BinaryClassSpecProtocol,
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
    ) -> Self:
        true_class_store = BinaryClassStore.from_class_names_and_spec(
            class_spec=class_spec, id_to_class=true
        )
        classification_results = BinaryClassificationResults.from_spec(
            class_spec=class_spec, id_to_class=predicted, id_to_prob_pos=probs_pos
        )
        resources = cls(
            true_class_store=true_class_store, classification_results=classification_results
        )
        return resources

    @classmethod
    def from_stores(
        cls,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Self:
        artifact_resources = cls(
            true_class_store=true_class_store, classification_results=classification_results
        )
        return artifact_resources

    def serialize(self) -> Mapping[str, BinaryClassificationRecord]:
        probs = self.classification_results.id_to_prob_pos
        probs = {str(identifier): prob for identifier, prob in probs.items()}
        return {
            identifier: BinaryClassificationRecord(**record, prob_pos=probs.get(identifier))
            for identifier, record in super().serialize().items()
        }
