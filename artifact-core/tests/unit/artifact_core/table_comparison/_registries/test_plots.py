from typing import Any

import pytest
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.base import (
    TableComparisonPlot,
)
from artifact_core.table_comparison._artifacts.plots.cdf import CDFPlot
from artifact_core.table_comparison._artifacts.plots.correlations import (
    CorrelationHeatmapJuxtapositionPlot,
)
from artifact_core.table_comparison._artifacts.plots.descriptive_stats import (
    DescriptiveStatsAlignmentPlot,
    FirstQuartileAlignmentPlot,
    MaxAlignmentPlot,
    MeanAlignmentPlot,
    MedianAlignmentPlot,
    MinAlignmentPlot,
    STDAlignmentPlot,
    ThirdQuartileAlignmentPlot,
    VarianceAlignmentPlot,
)
from artifact_core.table_comparison._artifacts.plots.pca import (
    PCAJuxtapositionPlot,
)
from artifact_core.table_comparison._artifacts.plots.pdf import PDFPlot
from artifact_core.table_comparison._artifacts.plots.truncated_svd import (
    TruncatedSVDJuxtapositionPlot,
)
from artifact_core.table_comparison._artifacts.plots.tsne import (
    TSNEJuxtapositionPlot,
)
from artifact_core.table_comparison._registries.plots import TableComparisonPlotRegistry
from artifact_core.table_comparison._types.plots import (
    TableComparisonPlots,
    TableComparisonPlotType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (TableComparisonPlots.PDF, PDFPlot),
        (TableComparisonPlots.CDF, CDFPlot),
        (TableComparisonPlots.DESCRIPTIVE_STATS_ALIGNMENT, DescriptiveStatsAlignmentPlot),
        (TableComparisonPlots.MEAN_ALIGNMENT, MeanAlignmentPlot),
        (TableComparisonPlots.STD_ALIGNMENT, STDAlignmentPlot),
        (TableComparisonPlots.VARIANCE_ALIGNMENT, VarianceAlignmentPlot),
        (TableComparisonPlots.MEDIAN_ALIGNMENT, MedianAlignmentPlot),
        (TableComparisonPlots.FIRST_QUARTILE_ALIGNMENT, FirstQuartileAlignmentPlot),
        (TableComparisonPlots.THIRD_QUARTILE_ALIGNMENT, ThirdQuartileAlignmentPlot),
        (TableComparisonPlots.MIN_ALIGNMENT, MinAlignmentPlot),
        (TableComparisonPlots.MAX_ALIGNMENT, MaxAlignmentPlot),
        (
            TableComparisonPlots.CORRELATION_HEATMAP_JUXTAPOSITION,
            CorrelationHeatmapJuxtapositionPlot,
        ),
        (TableComparisonPlots.PCA_JUXTAPOSITION, PCAJuxtapositionPlot),
        (TableComparisonPlots.TRUNCATED_SVD_JUXTAPOSITION, TruncatedSVDJuxtapositionPlot),
        (TableComparisonPlots.TSNE_JUXTAPOSITION, TSNEJuxtapositionPlot),
    ],
)
def test_get(
    resource_spec: TabularDataSpecProtocol,
    artifact_type: TableComparisonPlotType[Any],
    artifact_class: type[TableComparisonPlot],
) -> None:
    artifact = TableComparisonPlotRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
