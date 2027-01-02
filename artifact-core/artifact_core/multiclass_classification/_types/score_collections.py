from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ScoreCollection
from artifact_core.multiclass_classification._hyperparams.score_collections.ground_truth_prob import (  # noqa: E501
    GroundTruthProbStatsHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResourcesBase,
)

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class MulticlassClassificationScoreCollectionType(
    ArtifactType[
        MulticlassClassificationArtifactResourcesBase, ScoreCollection, ArtifactHyperparamsT
    ]
): ...


class MulticlassClassificationScoreCollections(ArtifactCatalog):
    PRECISION_BY_CLASS = MulticlassClassificationScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    RECALL_BY_CLASS = MulticlassClassificationScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    F1_BY_CLASS = MulticlassClassificationScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    ROC_AUC_BY_CLASS = MulticlassClassificationScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    PR_AUC_BY_CLASS = MulticlassClassificationScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    N_ITEMS_BY_CLASS = MulticlassClassificationScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_STATS = MulticlassClassificationScoreCollectionType(
        hyperparams_class=GroundTruthProbStatsHyperparams
    )
