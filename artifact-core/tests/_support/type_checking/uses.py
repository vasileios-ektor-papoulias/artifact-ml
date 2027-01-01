from collections.abc import Callable, Mapping
from typing import assert_type

from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.resources.classification.distribution_store import ClassDistributionStore
from artifact_core.binary_classification import (
    BinaryClassificationEngine,
    BinaryClassificationScoreCollections,
    BinaryClassificationScores,
    BinaryClassSpec,
)
from artifact_core.binary_classification.hyperparams import (
    BinarySampleSplit,
    ScoreStatsBySplitHyperparams,
    ScoreStatsByStatHyperparams,
)
from artifact_core.binary_classification.spi import (
    BinaryClassificationArtifactResources,
    BinaryClassificationScore,
)
from artifact_core.spi.artifact import NO_ARTIFACT_HYPERPARAMS, Artifact, NoArtifactHyperparams
from artifact_core.table_comparison import (
    TableComparisonEngine,
    TableComparisonPlots,
    TableComparisonScores,
)
from artifact_core.table_comparison.hyperparams import MeanJSDistanceScoreHyperparams
from artifact_core.typing import Score, ScoreCollection
from pandas import DataFrame

from tests._support.type_checking.toolkit import (
    ExtendedMeanHyperparams,
    MeanHyperparams,
    OtherToolkitScores,
    SpreadHyperparams,
    ToolkitEngine,
    ToolkitPlots,
    ToolkitResources,
    ToolkitScoreRegistry,
    ToolkitScores,
    ToolkitScoreType,
    ToolkitSpec,
)


def accepted_names() -> None:
    assert_type(ToolkitScores.MEAN, ToolkitScoreType[MeanHyperparams])
    assert_type(ToolkitScores.MEAN.hyperparams_class, type[MeanHyperparams])


def refused_names() -> None:
    print(ToolkitScores.MAEN)


def accepted_calls(engine: ToolkitEngine, resources: ToolkitResources) -> None:
    engine.produce_score(score_type=ToolkitScores.MEAN, resources=resources)
    engine.produce_score(
        score_type=ToolkitScores.MEAN, resources=resources, hyperparams=MeanHyperparams(trim=0.1)
    )
    engine.produce_score(
        score_type=ToolkitScores.MEAN,
        resources=resources,
        hyperparams=ExtendedMeanHyperparams(trim=0.1, comment="subclass"),
    )
    engine.produce_score(
        score_type=ToolkitScores.COUNT, resources=resources, hyperparams=NO_ARTIFACT_HYPERPARAMS
    )


def refused_hyperparams_of_another_artifact(
    engine: ToolkitEngine, resources: ToolkitResources
) -> None:
    engine.produce_score(
        score_type=ToolkitScores.MEAN, resources=resources, hyperparams=SpreadHyperparams(block=5)
    )
    engine.produce_score(
        score_type=ToolkitScores.MEAN, resources=resources, hyperparams=NO_ARTIFACT_HYPERPARAMS
    )
    engine.produce_score(
        score_type=ToolkitScores.COUNT, resources=resources, hyperparams=MeanHyperparams(trim=0.1)
    )


def refused_artifact_type_of_another_kind_or_toolkit(
    engine: ToolkitEngine, resources: ToolkitResources
) -> None:
    engine.produce_score(score_type=ToolkitPlots.MEAN, resources=resources)
    engine.produce_score(score_type=OtherToolkitScores.MEAN, resources=resources)


def refused_hyperparams_by_position(engine: ToolkitEngine, resources: ToolkitResources) -> None:
    engine.produce_score(ToolkitScores.MEAN, resources, MeanHyperparams(trim=0.1))


def accepted_table_comparisons(engine: TableComparisonEngine, real: DataFrame) -> None:
    score = engine.produce_dataset_comparison_score(
        score_type=TableComparisonScores.MEAN_JS_DISTANCE,
        dataset_real=real,
        dataset_synthetic=real,
        hyperparams=MeanJSDistanceScoreHyperparams(n_bins_cts_histogram=5, categorical_only=False),
    )
    assert_type(score, Score)


def refused_table_comparisons(engine: TableComparisonEngine, real: DataFrame) -> None:
    engine.produce_dataset_comparison_score(
        score_type=TableComparisonScores.CORRELATION_DISTANCE,
        dataset_real=real,
        dataset_synthetic=real,
        hyperparams=MeanJSDistanceScoreHyperparams(n_bins_cts_histogram=5, categorical_only=False),
    )
    engine.produce_dataset_comparison_score(
        score_type=TableComparisonPlots.PDF,
        dataset_real=real,
        dataset_synthetic=real,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )


def accepted_binary_classification(engine: BinaryClassificationEngine) -> None:
    scores = engine.produce_binary_classification_score_collection(
        score_collection_type=BinaryClassificationScoreCollections.SCORE_MEANS,
        true={0: "1"},
        predicted={0: "1"},
        hyperparams=ScoreStatsBySplitHyperparams(split_types=[BinarySampleSplit.POSITIVE]),
    )
    assert_type(scores, ScoreCollection)


def refused_binary_classification(engine: BinaryClassificationEngine) -> None:
    engine.produce_binary_classification_score_collection(
        score_collection_type=BinaryClassificationScoreCollections.SCORE_MEANS,
        true={0: "1"},
        predicted={0: "1"},
        hyperparams=ScoreStatsByStatHyperparams(stat_types=[]),
    )


def accepted_registrations() -> None:
    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitScores.MEAN)
    class Mean(Artifact[ToolkitResources, ToolkitSpec, MeanHyperparams, Score]): ...

    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitScores.COUNT)
    class Count(Artifact[ToolkitResources, ToolkitSpec, NoArtifactHyperparams, Score]): ...


def refused_registrations() -> None:
    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitScores.SPREAD)
    class OtherHyperparams(Artifact[ToolkitResources, ToolkitSpec, MeanHyperparams, Score]): ...

    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitPlots.MEAN)
    class OtherKind(Artifact[ToolkitResources, ToolkitSpec, MeanHyperparams, Score]): ...

    @ToolkitScoreRegistry.register_artifact(artifact_type=OtherToolkitScores.MEAN)
    class OtherToolkit(Artifact[ToolkitResources, ToolkitSpec, MeanHyperparams, Score]): ...


def accepted_identifiers(
    engine: BinaryClassificationEngine,
    spec: BinaryClassSpec,
    true: dict[int, str],
    probs_pos: Mapping[int, float],
) -> None:
    engine.produce_binary_classification_score(
        score_type=BinaryClassificationScores.ROC_AUC,
        true=true,
        predicted=true,
        probs_pos=probs_pos,
    )
    BinaryClassificationArtifactResources.from_spec(
        class_spec=spec, true=true, predicted=true, probs_pos=probs_pos
    )


def refused_identifiers_of_two_types(
    engine: BinaryClassificationEngine,
    spec: BinaryClassSpec,
    true: dict[int, str],
    probs_pos: dict[str, float],
) -> None:
    engine.produce_binary_classification_score(
        score_type=BinaryClassificationScores.ROC_AUC,
        true=true,
        predicted=true,
        probs_pos=probs_pos,
    )
    BinaryClassificationResults.from_spec(
        class_spec=spec, id_to_class=true, id_to_prob_pos=probs_pos
    )


def accepted_classification_types(spec: ClassSpec, binary: BinaryClassificationResults) -> None:
    store = ClassStore(class_spec=spec)
    distn_store = ClassDistributionStore(class_spec=spec)
    results = ClassificationResults(pred_store=store, distn_store=distn_store)
    assert_type(results, ClassificationResults[ClassSpec])
    assert_type(results.class_spec, ClassSpec)
    assert_type(binary.pred_store, BinaryClassStore)


def refused_classification_types(
    spec: ClassSpec,
    store: ClassStore[ClassSpec],
    results: ClassificationResults[ClassSpec],
    score: Callable[[BinaryClassSpec], BinaryClassificationScore[NoArtifactHyperparams]],
) -> None:
    BinaryClassStore(class_spec=spec)
    print(store.id_to_is_positive)
    print(results.id_to_prob_pos)
    score(spec)
    BinaryClassificationArtifactResources(true_class_store=store, classification_results=results)
