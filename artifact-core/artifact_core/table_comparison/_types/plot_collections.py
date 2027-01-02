from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import PlotCollection
from artifact_core.table_comparison._hyperparams.plot_collections.correlations import (
    CorrelationHeatmapsHyperparams,
)
from artifact_core.table_comparison._resources import TableComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class TableComparisonPlotCollectionType(
    ArtifactType[TableComparisonArtifactResources, PlotCollection, ArtifactHyperparamsT]
): ...


class TableComparisonPlotCollections(ArtifactCatalog):
    PDF = TableComparisonPlotCollectionType(hyperparams_class=NoArtifactHyperparams)
    CDF = TableComparisonPlotCollectionType(hyperparams_class=NoArtifactHyperparams)
    CORRELATION_HEATMAPS = TableComparisonPlotCollectionType(
        hyperparams_class=CorrelationHeatmapsHyperparams
    )
