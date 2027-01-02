from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core._libs.resources.binary_classification.distribution_store import (
    BinaryDistributionStore,
)
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core._libs.resources.regression.target_store import TargetStore

from tests._support.identifiers import (
    CLASS_SPEC,
    set_binary_probs,
    set_logits,
    set_multiclass_probs,
)

# The setters take any value: the tests pass wrong types on purpose.
parametrize_setters = pytest.mark.parametrize(
    "set_items, value",
    [
        (lambda mapping: TargetStore.build(id_to_value=mapping), 1.0),
        (lambda mapping: BinaryClassStore(class_spec=CLASS_SPEC, id_to_class_idx=mapping), 1),
        (
            lambda mapping: BinaryClassStore(class_spec=CLASS_SPEC).set_multiple_cat(
                id_to_class=mapping
            ),
            "A",
        ),
        (
            lambda mapping: BinaryClassificationResults.from_spec(
                class_spec=CLASS_SPEC, id_to_class=mapping
            ),
            "A",
        ),
        (
            lambda mapping: MulticlassClassificationResults.from_spec(
                class_spec=CLASS_SPEC, id_to_class=mapping
            ),
            "A",
        ),
        (
            lambda mapping: BinaryDistributionStore(class_spec=CLASS_SPEC).set_logit_pos_multiple(
                id_to_logit_pos=mapping
            ),
            0.5,
        ),
        (
            lambda mapping: BinaryDistributionStore(class_spec=CLASS_SPEC).set_probs_multiple(
                id_to_probs=mapping
            ),
            [0.5, 0.5],
        ),
        (set_binary_probs, 0.5),
        (set_multiclass_probs, [0.5, 0.5]),
        (set_logits, [0.5, 0.5]),
    ],
)


@parametrize_setters
def test_identifiers_of_a_series(set_items: Callable[[Any], object], value: object) -> None:
    set_items(pd.Series(data=[value, value], index=[0, 1], dtype=object))


@parametrize_setters
def test_repeated_identifiers_raise(set_items: Callable[[Any], object], value: object) -> None:
    with pytest.raises(ValueError, match=r"^1 identifier\(s\) appear more than once: \[0\]$"):
        set_items(pd.Series(data=[value, value], index=[0, 0], dtype=object))


@parametrize_setters
def test_other_types_raise(set_items: Callable[[Any], object], value: object) -> None:
    with pytest.raises(TypeError, match="^Expected a mapping from identifiers to values"):
        set_items([value, value])
