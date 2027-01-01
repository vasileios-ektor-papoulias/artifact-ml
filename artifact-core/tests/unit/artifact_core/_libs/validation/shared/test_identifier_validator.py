import re

import pytest
from artifact_core._libs.validation.shared.identifier_validator import IdentifierValidator


def test_require_same_ids() -> None:
    IdentifierValidator.require_same_ids(ids_true=[0, "a"], ids_pred=["a", 0])


@pytest.mark.parametrize(
    "ids_true, ids_pred, expected_match",
    [
        ([0, 1], [0], "missing in predictions: {1}"),
        ([0], [0, 1], "missing in truths: {1}"),
        ([0], [1], "missing in predictions: {0}; missing in truths: {1}"),
    ],
)
def test_require_same_ids_raises(
    ids_true: list[int], ids_pred: list[int], expected_match: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(expected_match)):
        IdentifierValidator.require_same_ids(ids_true=ids_true, ids_pred=ids_pred)
