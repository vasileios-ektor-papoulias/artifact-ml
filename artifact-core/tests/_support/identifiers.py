from typing import Any

from artifact_core._libs.resource_specs.binary_classification.spec import BinaryClassSpec
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core._utils.collections.entity_store import IdentifierType

CLASS_SPEC = BinaryClassSpec(class_names=["A", "B"], positive_class="B")
CLASSES: dict[IdentifierType, str] = {0: "A", 1: "B"}


# The setters take any value: the tests pass wrong types on purpose.
def set_binary_probs(mapping: Any) -> None:
    BinaryClassificationResults.from_spec(
        class_spec=CLASS_SPEC, id_to_class=CLASSES, id_to_prob_pos=mapping
    )


def set_multiclass_probs(mapping: Any) -> None:
    MulticlassClassificationResults.from_spec(
        class_spec=CLASS_SPEC, id_to_class=CLASSES, id_to_probs=mapping
    )


def set_logits(mapping: Any) -> None:
    results = BinaryClassificationResults.from_spec(class_spec=CLASS_SPEC, id_to_class={})
    results.set_multiple(id_to_class=CLASSES, id_to_logits=mapping)
