from artifact_core.binary_classification.hyperparams import ConfusionMatrixHyperparams
from artifact_core.multiclass_classification.hyperparams import ClassAverageHyperparams
from artifact_core.regression.hyperparams import TrueValueBinsHyperparams
from artifact_core.spi.artifact import NO_ARTIFACT_HYPERPARAMS
from artifact_core.table_comparison.hyperparams import (
    MeanJSDistanceScoreHyperparams,
    TSNEJuxtapositionPlotHyperparams,
)
from artifact_experiment.binary_classification import (
    BinaryClassificationArrays,
    BinaryClassificationScores,
)
from artifact_experiment.multiclass_classification import MulticlassClassificationScores
from artifact_experiment.regression import RegressionScoreCollections
from artifact_experiment.table_comparison import (
    HyperparamsOverride,
    TableComparisonPlan,
    TableComparisonPlots,
    TableComparisonPlotType,
    TableComparisonScores,
    TableComparisonScoreType,
)

from tests._support.dummy.factories.callback_factory import DummyCallbackFactory
from tests._support.dummy.hyperparams.scores import CustomScoreHyperparams, OffsetScoreHyperparams
from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.types.array_collections import DummyArrayCollections
from tests._support.dummy.types.arrays import DummyArrays
from tests._support.dummy.types.plot_collections import DummyPlotCollections
from tests._support.dummy.types.plots import DummyPlots
from tests._support.dummy.types.score_collections import DummyScoreCollections
from tests._support.dummy.types.scores import CustomScores, DummyScores


def accepted_overrides(
    js_distance: MeanJSDistanceScoreHyperparams,
    tsne: TSNEJuxtapositionPlotHyperparams,
    confusion_matrix: ConfusionMatrixHyperparams,
    average: ClassAverageHyperparams,
    bins: TrueValueBinsHyperparams,
) -> None:
    HyperparamsOverride(
        artifact_type=TableComparisonScores.MEAN_JS_DISTANCE, hyperparams=js_distance
    )
    HyperparamsOverride(artifact_type=TableComparisonPlots.TSNE_JUXTAPOSITION, hyperparams=tsne)
    HyperparamsOverride(
        artifact_type=BinaryClassificationArrays.CONFUSION_MATRIX, hyperparams=confusion_matrix
    )
    HyperparamsOverride(artifact_type=MulticlassClassificationScores.F1, hyperparams=average)
    HyperparamsOverride(
        artifact_type=RegressionScoreCollections.MAE_BY_TRUE_VALUE_BIN, hyperparams=bins
    )
    HyperparamsOverride(
        artifact_type=CustomScores.CUSTOM_SCORE, hyperparams=CustomScoreHyperparams(factor=2.0)
    )
    HyperparamsOverride(artifact_type=TableComparisonPlots.PDF, hyperparams=NO_ARTIFACT_HYPERPARAMS)


def refused_overrides(
    js_distance: MeanJSDistanceScoreHyperparams, tsne: TSNEJuxtapositionPlotHyperparams
) -> None:
    HyperparamsOverride(artifact_type=TableComparisonScores.MEAN_JS_DISTANCE, hyperparams=tsne)
    HyperparamsOverride(
        artifact_type=TableComparisonScores.MEAN_JS_DISTANCE, hyperparams={"categorical_only": True}
    )
    HyperparamsOverride(artifact_type=CustomScores.CUSTOM_SCORE, hyperparams=js_distance)
    HyperparamsOverride(artifact_type=TableComparisonPlots.PDF, hyperparams=tsne)
    HyperparamsOverride(artifact_type="MEAN_JS_DISTANCE", hyperparams=js_distance)


def accepted_plan() -> None:
    class Plan(TableComparisonPlan):
        @staticmethod
        def _get_score_types() -> list[TableComparisonScoreType]:
            return [TableComparisonScores.MEAN_JS_DISTANCE]

        @staticmethod
        def _get_plot_types() -> list[TableComparisonPlotType]:
            return [TableComparisonPlots.PDF, TableComparisonPlots.TSNE_JUXTAPOSITION]


def refused_plans() -> None:
    class PlanWithScoreAsPlot(TableComparisonPlan):
        @staticmethod
        def _get_plot_types() -> list[TableComparisonPlotType]:
            return [TableComparisonScores.MEAN_JS_DISTANCE]

    class PlanWithArtifactOfAnotherToolkit(TableComparisonPlan):
        @staticmethod
        def _get_score_types() -> list[TableComparisonScoreType]:
            return [BinaryClassificationScores.ACCURACY]

    class PlanWithString(TableComparisonPlan):
        @staticmethod
        def _get_score_types() -> list[TableComparisonScoreType]:
            return ["MEAN_JS_DISTANCE"]


def accepted_callbacks(resource_spec: DummyResourceSpec, offset: OffsetScoreHyperparams) -> None:
    DummyCallbackFactory.build_score_callback(
        score_type=DummyScores.OFFSET_SCORE, resource_spec=resource_spec
    )
    DummyCallbackFactory.build_score_callback(
        score_type=DummyScores.OFFSET_SCORE, resource_spec=resource_spec, hyperparams=offset
    )
    DummyCallbackFactory.build_array_callback(
        array_type=DummyArrays.FIRST_ARRAY, resource_spec=resource_spec
    )
    DummyCallbackFactory.build_array_callback(
        array_type=DummyArrays.FIRST_ARRAY,
        resource_spec=resource_spec,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    DummyCallbackFactory.build_plot_callback(
        plot_type=DummyPlots.FIRST_PLOT, resource_spec=resource_spec
    )
    DummyCallbackFactory.build_plot_callback(
        plot_type=DummyPlots.FIRST_PLOT,
        resource_spec=resource_spec,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    DummyCallbackFactory.build_score_collection_callback(
        score_collection_type=DummyScoreCollections.FIRST_SCORE_COLLECTION,
        resource_spec=resource_spec,
    )
    DummyCallbackFactory.build_score_collection_callback(
        score_collection_type=DummyScoreCollections.FIRST_SCORE_COLLECTION,
        resource_spec=resource_spec,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    DummyCallbackFactory.build_array_collection_callback(
        array_collection_type=DummyArrayCollections.FIRST_ARRAY_COLLECTION,
        resource_spec=resource_spec,
    )
    DummyCallbackFactory.build_array_collection_callback(
        array_collection_type=DummyArrayCollections.FIRST_ARRAY_COLLECTION,
        resource_spec=resource_spec,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    DummyCallbackFactory.build_plot_collection_callback(
        plot_collection_type=DummyPlotCollections.FIRST_PLOT_COLLECTION,
        resource_spec=resource_spec,
    )
    DummyCallbackFactory.build_plot_collection_callback(
        plot_collection_type=DummyPlotCollections.FIRST_PLOT_COLLECTION,
        resource_spec=resource_spec,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )


def refused_callbacks(
    resource_spec: DummyResourceSpec, tsne: TSNEJuxtapositionPlotHyperparams
) -> None:
    DummyCallbackFactory.build_score_callback(
        score_type=DummyScores.OFFSET_SCORE, resource_spec=resource_spec, hyperparams=tsne
    )
    DummyCallbackFactory.build_score_callback(
        score_type=DummyPlots.FIRST_PLOT, resource_spec=resource_spec
    )
    DummyCallbackFactory.build_score_callback(
        score_type="OFFSET_SCORE", resource_spec=resource_spec
    )
    DummyCallbackFactory.build_array_callback(
        array_type=DummyArrays.FIRST_ARRAY, resource_spec=resource_spec, hyperparams=tsne
    )
    DummyCallbackFactory.build_array_callback(
        array_type=DummyScores.OFFSET_SCORE, resource_spec=resource_spec
    )
    DummyCallbackFactory.build_array_callback(array_type="FIRST_ARRAY", resource_spec=resource_spec)
    DummyCallbackFactory.build_plot_callback(
        plot_type=DummyPlots.FIRST_PLOT, resource_spec=resource_spec, hyperparams=tsne
    )
    DummyCallbackFactory.build_plot_callback(
        plot_type=DummyArrays.FIRST_ARRAY, resource_spec=resource_spec
    )
    DummyCallbackFactory.build_plot_callback(plot_type="FIRST_PLOT", resource_spec=resource_spec)
    DummyCallbackFactory.build_score_collection_callback(
        score_collection_type=DummyScoreCollections.FIRST_SCORE_COLLECTION,
        resource_spec=resource_spec,
        hyperparams=tsne,
    )
    DummyCallbackFactory.build_score_collection_callback(
        score_collection_type=DummyPlotCollections.FIRST_PLOT_COLLECTION,
        resource_spec=resource_spec,
    )
    DummyCallbackFactory.build_score_collection_callback(
        score_collection_type="FIRST_SCORE_COLLECTION", resource_spec=resource_spec
    )
    DummyCallbackFactory.build_array_collection_callback(
        array_collection_type=DummyArrayCollections.FIRST_ARRAY_COLLECTION,
        resource_spec=resource_spec,
        hyperparams=tsne,
    )
    DummyCallbackFactory.build_array_collection_callback(
        array_collection_type=DummyScoreCollections.FIRST_SCORE_COLLECTION,
        resource_spec=resource_spec,
    )
    DummyCallbackFactory.build_array_collection_callback(
        array_collection_type="FIRST_ARRAY_COLLECTION", resource_spec=resource_spec
    )
    DummyCallbackFactory.build_plot_collection_callback(
        plot_collection_type=DummyPlotCollections.FIRST_PLOT_COLLECTION,
        resource_spec=resource_spec,
        hyperparams=tsne,
    )
    DummyCallbackFactory.build_plot_collection_callback(
        plot_collection_type=DummyArrayCollections.FIRST_ARRAY_COLLECTION,
        resource_spec=resource_spec,
    )
    DummyCallbackFactory.build_plot_collection_callback(
        plot_collection_type="FIRST_PLOT_COLLECTION", resource_spec=resource_spec
    )
