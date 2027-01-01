from typing import Any

import pytest
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationScoreCollection,
)
from artifact_core.multiclass_classification._artifacts.score_collections.ground_truth_prob import (
    GroundTruthProbStats,
)
from artifact_core.multiclass_classification._artifacts.score_collections.metrics_by_class import (
    F1ByClass,
    NItemsByClass,
    PrecisionByClass,
    RecallByClass,
)
from artifact_core.multiclass_classification._artifacts.score_collections.one_vs_rest import (
    PRAUCByClass,
    ROCAUCByClass,
)
from artifact_core.multiclass_classification._registries.score_collections import (
    MulticlassClassificationScoreCollectionRegistry,
)
from artifact_core.multiclass_classification._types.score_collections import (
    MulticlassClassificationScoreCollections,
    MulticlassClassificationScoreCollectionType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (MulticlassClassificationScoreCollections.PRECISION_BY_CLASS, PrecisionByClass),
        (MulticlassClassificationScoreCollections.RECALL_BY_CLASS, RecallByClass),
        (MulticlassClassificationScoreCollections.F1_BY_CLASS, F1ByClass),
        (MulticlassClassificationScoreCollections.ROC_AUC_BY_CLASS, ROCAUCByClass),
        (MulticlassClassificationScoreCollections.PR_AUC_BY_CLASS, PRAUCByClass),
        (MulticlassClassificationScoreCollections.N_ITEMS_BY_CLASS, NItemsByClass),
        (MulticlassClassificationScoreCollections.GROUND_TRUTH_PROB_STATS, GroundTruthProbStats),
    ],
)
def test_get(
    resource_spec: ClassSpecProtocol,
    artifact_type: MulticlassClassificationScoreCollectionType[Any],
    artifact_class: type[MulticlassClassificationScoreCollection],
) -> None:
    artifact = MulticlassClassificationScoreCollectionRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
