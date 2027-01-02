from collections.abc import Mapping, Sequence
from typing import Self, TypeVar

from artifact_core._domains.classification.resources import (
    ClassificationArtifactResources,
    ClassificationRecord,
)
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core._libs.resources.classification.distribution_store import ClassDistribution
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core._utils.collections.entity_store import IdentifierType

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)

MulticlassClassificationArtifactResourcesBase = ClassificationArtifactResources[
    MulticlassClassStore, MulticlassClassificationResults
]


class MulticlassClassificationRecord(ClassificationRecord):
    probs: Mapping[str, float] | None


class MulticlassClassificationArtifactResources(MulticlassClassificationArtifactResourcesBase):
    @classmethod
    def build(
        cls,
        class_names: Sequence[str],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        label_name: str | None = None,
    ) -> Self:
        class_spec = ClassSpec(class_names=class_names, label_name=label_name)
        return cls.from_spec(class_spec=class_spec, true=true, predicted=predicted, probs=probs)

    @classmethod
    def from_spec(
        cls,
        class_spec: ClassSpecProtocol,
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
    ) -> Self:
        true_class_store = MulticlassClassStore.from_class_names_and_spec(
            class_spec=class_spec, id_to_class=true
        )
        classification_results = MulticlassClassificationResults.from_spec(
            class_spec=class_spec, id_to_class=predicted, id_to_probs=probs
        )
        return cls.from_stores(
            true_class_store=true_class_store, classification_results=classification_results
        )

    @classmethod
    def from_stores(
        cls,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> Self:
        return cls(true_class_store=true_class_store, classification_results=classification_results)

    def serialize(self) -> Mapping[str, MulticlassClassificationRecord]:
        class_names = self.classification_results.class_names
        probs = {
            str(identifier): {
                class_name: float(prob) for class_name, prob in zip(class_names, arr_probs)
            }
            for identifier, arr_probs in self.classification_results.id_to_probs.items()
        }
        return {
            identifier: MulticlassClassificationRecord(**record, probs=probs.get(identifier))
            for identifier, record in super().serialize().items()
        }
