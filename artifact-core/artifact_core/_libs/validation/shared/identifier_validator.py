from collections.abc import Iterable

from artifact_core._utils.collections.entity_store import IdentifierType


class IdentifierValidator:
    @staticmethod
    def require_same_ids(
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
