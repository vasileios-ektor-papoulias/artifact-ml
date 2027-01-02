from collections.abc import Mapping, Sequence
from typing import Self, TypeVar

from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.resources.classification.distribution_store import (
    ClassDistribution,
    ClassDistributionStore,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._utils.collections.entity_map_reader import EntityMapReader
from artifact_core._utils.collections.entity_store import IdentifierType

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class MulticlassClassificationResults(ClassificationResults[ClassSpecProtocol]):
    @classmethod
    def build(
        cls,
        class_names: Sequence[str],
        id_to_class: Mapping[IdentifierT, str],
        id_to_probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        label_name: str | None = None,
    ) -> Self:
        class_spec = ClassSpec(class_names=class_names, label_name=label_name)
        return cls.from_spec(
            class_spec=class_spec, id_to_class=id_to_class, id_to_probs=id_to_probs
        )

    @classmethod
    def from_spec(
        cls,
        class_spec: ClassSpecProtocol,
        id_to_class: Mapping[IdentifierT, str],
        id_to_probs: Mapping[IdentifierT, ClassDistribution] | None = None,
    ) -> Self:
        classification_results = cls(
            pred_store=MulticlassClassStore(class_spec=class_spec),
            distn_store=ClassDistributionStore(class_spec=class_spec),
        )
        classification_results.set_multiple_with_probs(
            id_to_class=id_to_class, id_to_probs=id_to_probs
        )
        return classification_results

    def set_multiple_with_probs(
        self,
        id_to_class: Mapping[IdentifierT, str],
        id_to_probs: Mapping[IdentifierT, ClassDistribution] | None = None,
    ) -> None:
        id_to_class = EntityMapReader.read(mapping=id_to_class)
        id_to_probs = EntityMapReader.read(mapping=id_to_probs) if id_to_probs is not None else {}
        unknown = [identifier for identifier in id_to_probs if identifier not in id_to_class]
        if unknown:
            raise ValueError(f"Probabilities of items without a predicted class: {unknown[:5]}")
        for identifier, class_name in id_to_class.items():
            probs = id_to_probs.get(identifier)
            self.set_single_with_probs(
                identifier=identifier, predicted_class=class_name, probs=probs
            )

    def set_single_with_probs(
        self,
        identifier: IdentifierType,
        predicted_class: str,
        probs: ClassDistribution | None = None,
    ) -> None:
        self._set_prediction(identifier=identifier, class_name=predicted_class)
        if probs is None:
            self._set_inferred_distribution(
                identifier=identifier,
                class_name=predicted_class,
                distribution_inference_type=self._distn_inference_type,
            )
        else:
            self._distn_store.set_probs(identifier=identifier, probs=probs)
