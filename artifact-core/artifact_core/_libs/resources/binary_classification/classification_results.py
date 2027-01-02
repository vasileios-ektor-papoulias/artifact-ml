from collections.abc import Mapping, Sequence
from typing import Self, TypeVar

from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resource_specs.binary_classification.spec import BinaryClassSpec
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.distribution_store import (
    BinaryDistributionStore,
)
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
    DistributionInferenceType,
)
from artifact_core._libs.tools.calculators.sigmoid_calculator import SigmoidCalculator
from artifact_core._utils.collections.entity_map_reader import EntityMapReader
from artifact_core._utils.collections.entity_store import IdentifierType

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class BinaryClassificationResults(ClassificationResults[BinaryClassSpecProtocol]):
    _distn_inference_type = DistributionInferenceType.CONCENTRATED

    def __init__(self, pred_store: BinaryClassStore, distn_store: BinaryDistributionStore):
        super().__init__(pred_store=pred_store, distn_store=distn_store)
        self._binary_pred_store = pred_store
        self._binary_distn_store = distn_store

    @classmethod
    def build(
        cls,
        class_names: Sequence[str],
        positive_class: str,
        id_to_class: Mapping[IdentifierT, str],
        id_to_prob_pos: Mapping[IdentifierT, float] | None = None,
        label_name: str | None = None,
    ) -> Self:
        class_spec = BinaryClassSpec(
            class_names=class_names, positive_class=positive_class, label_name=label_name
        )
        classification_results = cls.from_spec(
            class_spec=class_spec, id_to_class=id_to_class, id_to_prob_pos=id_to_prob_pos
        )
        return classification_results

    @classmethod
    def from_spec(
        cls,
        class_spec: BinaryClassSpecProtocol,
        id_to_class: Mapping[IdentifierT, str],
        id_to_prob_pos: Mapping[IdentifierT, float] | None = None,
    ) -> Self:
        pred_store = BinaryClassStore.from_class_names_and_spec(class_spec=class_spec)
        distn_store = BinaryDistributionStore.from_spec(class_spec=class_spec)
        classification_results = cls(pred_store=pred_store, distn_store=distn_store)
        if id_to_class is not None:
            classification_results.set_multiple_binary(
                id_to_class=id_to_class, id_to_prob_pos=id_to_prob_pos
            )
        return classification_results

    @property
    def pred_store(self) -> BinaryClassStore:
        return self._binary_pred_store

    @property
    def distn_store(self) -> BinaryDistributionStore:
        return self._binary_distn_store

    @property
    def positive_class(self) -> str:
        return self.class_spec.positive_class

    @property
    def negative_class(self) -> str:
        return self.class_spec.negative_class

    @property
    def id_to_predicted_positive(self) -> dict[IdentifierType, bool]:
        return self._binary_pred_store.id_to_is_positive

    @property
    def id_to_predicted_negative(self) -> dict[IdentifierType, bool]:
        return self._binary_pred_store.id_to_is_negative

    @property
    def id_to_prob_pos(self) -> dict[IdentifierType, float]:
        return self._binary_distn_store.id_to_prob_pos

    @property
    def id_to_prob_neg(self) -> dict[IdentifierType, float]:
        return self._binary_distn_store.id_to_prob_neg

    @property
    def id_to_logit_pos(self) -> dict[IdentifierType, float]:
        return self._binary_distn_store.id_to_logit_pos

    @property
    def id_to_logit_neg(self) -> dict[IdentifierType, float]:
        return self._binary_distn_store.id_to_logit_neg

    def predicted_class_is_positive(self, identifier: IdentifierType) -> bool:
        return self._binary_pred_store.stored_class_is_positive(identifier=identifier)

    def predicted_class_is_negative(self, identifier: IdentifierType) -> bool:
        return self._binary_pred_store.stored_class_is_negative(identifier=identifier)

    def get_prob_pos(self, identifier: IdentifierType) -> float:
        return self._binary_distn_store.get_prob_pos(identifier=identifier)

    def get_prob_neg(self, identifier: IdentifierType) -> float:
        return self._binary_distn_store.get_prob_neg(identifier=identifier)

    def get_logit_pos(self, identifier: IdentifierType) -> float:
        return self._binary_distn_store.get_logit_pos(identifier=identifier)

    def get_logit_neg(self, identifier: IdentifierType) -> float:
        return self._binary_distn_store.get_logit_neg(identifier=identifier)

    def get_probs_pos_neg(self, identifier: IdentifierType) -> tuple[float, float]:
        return self._binary_distn_store.get_probs_pos_neg(identifier=identifier)

    def get_logits_pos_neg(self, identifier: IdentifierType) -> tuple[float, float]:
        return self._binary_distn_store.get_logits_pos_neg(identifier=identifier)

    def set_single_binary(
        self,
        identifier: IdentifierType,
        predicted_class: str,
        prob_pos: float | None = None,
    ) -> None:
        self._set_entry_binary(identifier=identifier, class_name=predicted_class, prob_pos=prob_pos)

    def set_multiple_binary(
        self,
        id_to_class: Mapping[IdentifierT, str],
        id_to_prob_pos: Mapping[IdentifierT, float] | None = None,
    ) -> None:
        id_to_class = EntityMapReader.read(mapping=id_to_class)
        id_to_prob_pos = (
            EntityMapReader.read(mapping=id_to_prob_pos) if id_to_prob_pos is not None else {}
        )
        for identifier, class_name in id_to_class.items():
            prob_pos = id_to_prob_pos.get(identifier)
            self._set_entry_binary(identifier=identifier, class_name=class_name, prob_pos=prob_pos)

    def _set_entry_binary(
        self,
        identifier: IdentifierType,
        class_name: str,
        prob_pos: float | None = None,
    ) -> None:
        self._set_prediction(identifier=identifier, class_name=class_name)
        self._set_distribution_binary(
            identifier=identifier, class_name=class_name, prob_pos=prob_pos
        )

    def _set_distribution_binary(
        self,
        identifier: IdentifierType,
        class_name: str,
        prob_pos: float | None = None,
    ) -> None:
        if prob_pos is None:
            self._set_inferred_distribution(
                identifier=identifier,
                class_name=class_name,
                distribution_inference_type=self._distn_inference_type,
            )
        else:
            logit_pos = SigmoidCalculator.compute_logit(prob=prob_pos)
            self._binary_distn_store.set_logit_pos(identifier=identifier, logit_pos=logit_pos)
