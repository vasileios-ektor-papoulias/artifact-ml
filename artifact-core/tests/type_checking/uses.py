from typing import Union, assert_type

from artifact_core.binary_classification import (
    BinaryClassificationEngine,
    BinaryClassificationScoreCollectionType,
)
from artifact_core.binary_classification.hyperparams import (
    BinarySampleSplit,
    ScoreStatsBySplitHyperparams,
    ScoreStatsByStatHyperparams,
)
from artifact_core.spi.artifact import NO_ARTIFACT_HYPERPARAMS, Artifact, NoArtifactHyperparams
from artifact_core.table_comparison import (
    TableComparisonEngine,
    TableComparisonPlotType,
    TableComparisonScoreType,
)
from artifact_core.table_comparison.hyperparams import MeanJSDistanceScoreHyperparams
from artifact_core.typing import Plot, Score, ScoreCollection
from pandas import DataFrame

from tests.type_checking.toolkit import (
    ExtendedMeanHyperparams,
    MeanHyperparams,
    SpreadHyperparams,
    StringValuedToolkitEngine,
    StringValuedToolkitScoreType,
    ToolkitEngine,
    ToolkitPlotType,
    ToolkitResources,
    ToolkitScoreRegistry,
    ToolkitScoreType,
    ToolkitSpec,
)


def accepted_calls_by_artifact_type(engine: ToolkitEngine, resources: ToolkitResources) -> None:
    engine.produce_score(score_type=ToolkitScoreType.MEAN, resources=resources)
    engine.produce_score(
        score_type=ToolkitScoreType.MEAN,
        resources=resources,
        hyperparams=MeanHyperparams(trim=0.1),
    )
    engine.produce_score(
        score_type=ToolkitScoreType.MEAN,
        resources=resources,
        hyperparams=ExtendedMeanHyperparams(trim=0.1, comment="subclass"),
    )
    engine.produce_score(
        score_type=ToolkitScoreType.COUNT,
        resources=resources,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )


def accepted_calls_by_string(engine: ToolkitEngine, resources: ToolkitResources) -> None:
    engine.produce_score(score_type="CUSTOM", resources=resources)
    engine.produce_score(
        score_type="CUSTOM", resources=resources, hyperparams=MeanHyperparams(trim=0.1)
    )
    engine.produce_score(score_type="CUSTOM", resources=resources, hyperparams={"trim": 0.1})


def accepted_calls_by_variable(
    engine: ToolkitEngine,
    resources: ToolkitResources,
    member: ToolkitScoreType,
    member_or_string: Union[ToolkitScoreType, str],
) -> None:
    engine.produce_score(score_type=member, resources=resources)
    engine.produce_score(score_type=member_or_string, resources=resources)
    engine.produce_score(
        score_type=member, resources=resources, hyperparams=SpreadHyperparams(block=5)
    )


def accepted_calls_by_string_valued_artifact_type(
    engine: StringValuedToolkitEngine, resources: ToolkitResources
) -> None:
    engine.produce_score(score_type=StringValuedToolkitScoreType.MEAN, resources=resources)


def refused_hyperparams_of_another_artifact(
    engine: ToolkitEngine, resources: ToolkitResources
) -> None:
    engine.produce_score(
        score_type=ToolkitScoreType.MEAN,
        resources=resources,
        hyperparams=SpreadHyperparams(block=5),
    )
    engine.produce_score(
        score_type=ToolkitScoreType.MEAN, resources=resources, hyperparams=NO_ARTIFACT_HYPERPARAMS
    )
    engine.produce_score(
        score_type=ToolkitScoreType.COUNT,
        resources=resources,
        hyperparams=MeanHyperparams(trim=0.1),
    )


def refused_member_of_another_artifact_type(
    engine: ToolkitEngine, resources: ToolkitResources
) -> None:
    engine.produce_score(score_type=ToolkitPlotType.MEAN, resources=resources)
    engine.produce_score(
        score_type=ToolkitPlotType.MEAN,
        resources=resources,
        hyperparams=MeanHyperparams(trim=0.1),
    )


def refused_key_in_place_of_the_artifact_type(
    engine: ToolkitEngine, resources: ToolkitResources
) -> None:
    engine.produce_score(score_type=ToolkitScoreType.MEAN.value, resources=resources)
    engine.produce_score(
        score_type=ToolkitScoreType.MEAN.value,
        resources=resources,
        hyperparams=MeanHyperparams(trim=0.1),
    )
    engine.produce_score(
        score_type=ToolkitScoreType.MEAN.artifact_key,
        resources=resources,
        hyperparams=MeanHyperparams(trim=0.1),
    )


def refused_mapping_for_an_artifact_type(
    engine: ToolkitEngine, resources: ToolkitResources
) -> None:
    engine.produce_score(
        score_type=ToolkitScoreType.MEAN, resources=resources, hyperparams={"trim": 0.1}
    )


def refused_hyperparams_for_a_string_valued_artifact_type(
    engine: StringValuedToolkitEngine, resources: ToolkitResources
) -> None:
    engine.produce_score(
        score_type=StringValuedToolkitScoreType.MEAN,
        resources=resources,
        hyperparams=MeanHyperparams(trim=0.1),
    )


def refused_positional_hyperparams(engine: ToolkitEngine, resources: ToolkitResources) -> None:
    engine.produce_score("CUSTOM", resources, MeanHyperparams(trim=0.1))


def accepted_table_comparisons(engine: TableComparisonEngine, real: DataFrame) -> None:
    score = engine.produce_dataset_comparison_score(
        score_type=TableComparisonScoreType.MEAN_JS_DISTANCE,
        dataset_real=real,
        dataset_synthetic=real,
        hyperparams=MeanJSDistanceScoreHyperparams(n_bins_cts_histogram=5, categorical_only=False),
    )
    assert_type(score, Score)


def refused_table_comparisons(engine: TableComparisonEngine, real: DataFrame) -> None:
    engine.produce_dataset_comparison_score(
        score_type=TableComparisonScoreType.CORRELATION_DISTANCE,
        dataset_real=real,
        dataset_synthetic=real,
        hyperparams=MeanJSDistanceScoreHyperparams(n_bins_cts_histogram=5, categorical_only=False),
    )
    engine.produce_dataset_comparison_score(
        score_type=TableComparisonPlotType.PDF,
        dataset_real=real,
        dataset_synthetic=real,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )


def accepted_binary_classification(engine: BinaryClassificationEngine) -> None:
    scores = engine.produce_binary_classification_score_collection(
        score_collection_type=BinaryClassificationScoreCollectionType.SCORE_MEANS,
        true={0: "1"},
        predicted={0: "1"},
        hyperparams=ScoreStatsBySplitHyperparams(split_types=[BinarySampleSplit.POSITIVE]),
    )
    assert_type(scores, ScoreCollection)


def refused_binary_classification(engine: BinaryClassificationEngine) -> None:
    engine.produce_binary_classification_score_collection(
        score_collection_type=BinaryClassificationScoreCollectionType.SCORE_MEANS,
        true={0: "1"},
        predicted={0: "1"},
        hyperparams=ScoreStatsByStatHyperparams(stat_types=[]),
    )


def accepted_registrations() -> None:
    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitScoreType.MEAN)
    class Mean(Artifact[ToolkitResources, ToolkitSpec, MeanHyperparams, Score]): ...

    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitScoreType.COUNT)
    class Count(Artifact[ToolkitResources, ToolkitSpec, NoArtifactHyperparams, Score]): ...

    @ToolkitScoreRegistry.register_custom_artifact(artifact_type="CUSTOM")
    class Custom(Artifact[ToolkitResources, ToolkitSpec, SpreadHyperparams, Score]): ...


def refused_registrations() -> None:
    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitScoreType.SPREAD)
    class OtherHyperparams(Artifact[ToolkitResources, ToolkitSpec, MeanHyperparams, Score]): ...

    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitScoreType.MEAN)
    class OtherResult(Artifact[ToolkitResources, ToolkitSpec, MeanHyperparams, Plot]): ...

    @ToolkitScoreRegistry.register_artifact(artifact_type=ToolkitPlotType.MEAN)
    class OtherArtifactType(Artifact[ToolkitResources, ToolkitSpec, MeanHyperparams, Score]): ...
