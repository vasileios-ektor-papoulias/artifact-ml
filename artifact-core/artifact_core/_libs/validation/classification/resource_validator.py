from collections.abc import Iterable

from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._utils.collections.entity_store import IdentifierType


class ClassificationResourceValidator:
    @classmethod
    def validate(
        cls,
        true_class_store: ClassStore[ClassSpecProtocol],
        classification_results: ClassificationResults[ClassSpecProtocol],
    ) -> None:
        cls._require_non_empty_true(true_class_store)
        cls._require_non_empty_results(classification_results)
        cls._require_same_ids(true_class_store.ids, classification_results.ids)
        cls._require_compatible_specs(
            true_class_store=true_class_store,
            classification_results=classification_results,
        )

    @staticmethod
    def _require_non_empty_true(true_category_store: ClassStore[ClassSpecProtocol]) -> None:
        if len(true_category_store) == 0:
            raise ValueError("Expected non-empty true_categories store.")

    @staticmethod
    def _require_non_empty_results(
        classification_results: ClassificationResults[ClassSpecProtocol],
    ) -> None:
        if len(classification_results) == 0:
            raise ValueError("Expected non-empty classification_results.")

    @staticmethod
    def _require_same_ids(
        ids_true: Iterable[IdentifierType], ids_pred: Iterable[IdentifierType]
    ) -> None:
        set_true, set_pred = set(ids_true), set(ids_pred)
        if set_true != set_pred:
            diff_true = set_true - set_pred
            diff_pred = set_pred - set_true
            msgs = []
            if diff_true:
                msgs.append(f"missing in predictions: {diff_true}")
            if diff_pred:
                msgs.append(f"missing in truths: {diff_pred}")
            raise ValueError("IDs mismatch between true and predicted: " + "; ".join(msgs))

    @staticmethod
    def _require_compatible_specs(
        true_class_store: ClassStore[ClassSpecProtocol],
        classification_results: ClassificationResults[ClassSpecProtocol],
    ) -> None:
        spec_true = true_class_store.class_spec
        spec_pred = classification_results.class_spec
        if spec_true != spec_pred:
            raise ValueError(
                "Class specification mismatch between ground truth and predictions.\n"
                f"- true: {spec_true}\n"
                f"- predicted: {spec_pred}"
            )
