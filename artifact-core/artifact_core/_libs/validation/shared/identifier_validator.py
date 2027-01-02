from collections.abc import Iterable

from artifact_core._utils.collections.entity_store import IdentifierType
from artifact_core._utils.collections.previewer import Previewer


class IdentifierValidator:
    @staticmethod
    def require_same_ids(
        ids_true: Iterable[IdentifierType], ids_pred: Iterable[IdentifierType]
    ) -> None:
        ls_true, ls_pred = list(ids_true), list(ids_pred)
        set_true, set_pred = set(ls_true), set(ls_pred)
        if set_true != set_pred:
            diff_true = [identifier for identifier in ls_true if identifier not in set_pred]
            diff_pred = [identifier for identifier in ls_pred if identifier not in set_true]
            msgs = []
            if diff_true:
                msgs.append(
                    f"{len(diff_true)} missing in predictions: {Previewer.preview(diff_true)}"
                )
            if diff_pred:
                msgs.append(f"{len(diff_pred)} missing in truths: {Previewer.preview(diff_pred)}")
            raise ValueError("IDs mismatch between true and predicted: " + "; ".join(msgs))

    @staticmethod
    def require_distinct_text(ids: Iterable[IdentifierType]) -> None:
        text_to_id: dict[str, IdentifierType] = {}
        for identifier in ids:
            taken_by = text_to_id.setdefault(str(identifier), identifier)
            if taken_by != identifier:
                raise ValueError(
                    f"Identifiers {taken_by!r} and {identifier!r} are both written as "
                    f"{str(identifier)!r}, so they can't be told apart once exported."
                )
