from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._libs.validation.shared.identifier_validator import IdentifierValidator


class RegressionResourceValidator:
    @classmethod
    def validate(cls, true_store: TargetStore, predicted_store: TargetStore) -> None:
        cls._require_items(true_store=true_store)
        IdentifierValidator.require_same_ids(ids_true=true_store.ids, ids_pred=predicted_store.ids)
        cls._require_same_target(true_store=true_store, predicted_store=predicted_store)

    @staticmethod
    def _require_items(true_store: TargetStore) -> None:
        if len(true_store) == 0:
            raise ValueError("Expected at least one true value.")

    @staticmethod
    def _require_same_target(true_store: TargetStore, predicted_store: TargetStore) -> None:
        if true_store.target_spec != predicted_store.target_spec:
            raise ValueError(
                "Target specification mismatch between true and predicted values.\n"
                f"- true: {true_store.target_spec}\n"
                f"- predicted: {predicted_store.target_spec}"
            )
