from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.validation.shared.identifier_validator import IdentifierValidator


class ClassificationResourceValidator:
    @classmethod
    def validate(
        cls,
        true_class_store: ClassStore[ClassSpecProtocol],
        classification_results: ClassificationResults[ClassSpecProtocol],
        resource_spec: ClassSpecProtocol,
    ) -> None:
        cls._require_non_empty_true(true_class_store)
        cls._require_non_empty_results(classification_results)
        IdentifierValidator.require_same_ids(
            ids_true=true_class_store.ids, ids_pred=classification_results.ids
        )
        cls._require_compatible_specs(
            true_class_store=true_class_store,
            classification_results=classification_results,
        )
        cls._require_resource_spec(true_class_store=true_class_store, resource_spec=resource_spec)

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

    @staticmethod
    def _require_resource_spec(
        true_class_store: ClassStore[ClassSpecProtocol], resource_spec: ClassSpecProtocol
    ) -> None:
        if true_class_store.class_spec != resource_spec:
            raise ValueError(
                "Class specification mismatch between the artifact and the data.\n"
                f"- artifact: {resource_spec}\n"
                f"- data: {true_class_store.class_spec}"
            )
