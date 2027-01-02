from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Plot
from artifact_core.table_comparison._hyperparams.plots.correlations import (
    CorrelationHeatmapJuxtapositionPlotHyperparams,
)
from artifact_core.table_comparison._hyperparams.plots.pca import PCAJuxtapositionPlotHyperparams
from artifact_core.table_comparison._hyperparams.plots.truncated_svd import (
    TruncatedSVDJuxtapositionPlotHyperparams,
)
from artifact_core.table_comparison._hyperparams.plots.tsne import TSNEJuxtapositionPlotHyperparams
from artifact_core.table_comparison._resources import TableComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class TableComparisonPlotType(
    ArtifactType[TableComparisonArtifactResources, Plot, ArtifactHyperparamsT]
): ...


class TableComparisonPlots(ArtifactCatalog):
    PDF = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    CDF = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    DESCRIPTIVE_STATS_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    MEAN_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    STD_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    VARIANCE_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    MEDIAN_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    FIRST_QUARTILE_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    THIRD_QUARTILE_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    MIN_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    MAX_ALIGNMENT = TableComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
    CORRELATION_HEATMAP_JUXTAPOSITION = TableComparisonPlotType(
        hyperparams_class=CorrelationHeatmapJuxtapositionPlotHyperparams
    )
    PCA_JUXTAPOSITION = TableComparisonPlotType(hyperparams_class=PCAJuxtapositionPlotHyperparams)
    TRUNCATED_SVD_JUXTAPOSITION = TableComparisonPlotType(
        hyperparams_class=TruncatedSVDJuxtapositionPlotHyperparams
    )
    TSNE_JUXTAPOSITION = TableComparisonPlotType(hyperparams_class=TSNEJuxtapositionPlotHyperparams)
