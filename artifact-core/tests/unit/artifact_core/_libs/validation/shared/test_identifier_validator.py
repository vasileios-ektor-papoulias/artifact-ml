import re

import pytest
from artifact_core._libs.validation.shared.identifier_validator import IdentifierValidator


def test_require_same_ids() -> None:
    IdentifierValidator.require_same_ids(ids_true=[0, "a"], ids_pred=["a", 0])


@pytest.mark.parametrize(
    "ids_true, ids_pred, expected_match",
    [
        ([0, 1], [0], "1 missing in predictions: [1]"),
        ([0], [0, 1], "1 missing in truths: [1]"),
        ([0], [1], "1 missing in predictions: [0]; 1 missing in truths: [1]"),
        (list(range(100)), [0], "99 missing in predictions: [1, 2, 3, 4, 5]..."),
    ],
)
def test_require_same_ids_raises(
    ids_true: list[int], ids_pred: list[int], expected_match: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(expected_match)):
        IdentifierValidator.require_same_ids(ids_true=ids_true, ids_pred=ids_pred)


def test_require_distinct_text() -> None:
    IdentifierValidator.require_distinct_text(ids=[0, "a", 1, 0])


def test_require_distinct_text_raises() -> None:
    with pytest.raises(ValueError, match=re.escape("Identifiers 1 and '1' are both written as")):
        IdentifierValidator.require_distinct_text(ids=[0, 1, "1"])
