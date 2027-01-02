from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._libs.validation.shared.identifier_validator import IdentifierValidator


class RegressionResourceValidator:
    @classmethod
    def validate(
        cls,
        true_store: TargetStore,
        predicted_store: TargetStore,
        resource_spec: TargetSpecProtocol,
    ) -> None:
        cls._require_items(true_store=true_store)
        IdentifierValidator.require_same_ids(ids_true=true_store.ids, ids_pred=predicted_store.ids)
        cls._require_same_target(true_store=true_store, predicted_store=predicted_store)
        cls._require_resource_spec(true_store=true_store, resource_spec=resource_spec)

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

    @staticmethod
    def _require_resource_spec(true_store: TargetStore, resource_spec: TargetSpecProtocol) -> None:
        if true_store.target_spec != resource_spec:
            raise ValueError(
                "Target specification mismatch between the artifact and the data.\n"
                f"- artifact: {resource_spec}\n"
                f"- data: {true_store.target_spec}"
            )
