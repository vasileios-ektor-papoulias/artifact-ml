from typing import Any

import pytest
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.base import (
    TableComparisonPlotCollection,
)
from artifact_core.table_comparison._artifacts.plot_collections.cdf import (
    CDFPlots,
)
from artifact_core.table_comparison._artifacts.plot_collections.correlations import (
    CorrelationHeatmaps,
)
from artifact_core.table_comparison._artifacts.plot_collections.pdf import (
    PDFPlots,
)
from artifact_core.table_comparison._registries.plot_collections import (
    TableComparisonPlotCollectionRegistry,
)
from artifact_core.table_comparison._types.plot_collections import (
    TableComparisonPlotCollections,
    TableComparisonPlotCollectionType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (TableComparisonPlotCollections.CDF, CDFPlots),
        (TableComparisonPlotCollections.PDF, PDFPlots),
        (TableComparisonPlotCollections.CORRELATION_HEATMAPS, CorrelationHeatmaps),
    ],
)
def test_get(
    resource_spec: TabularDataSpecProtocol,
    artifact_type: TableComparisonPlotCollectionType[Any],
    artifact_class: type[TableComparisonPlotCollection],
) -> None:
    artifact = TableComparisonPlotCollectionRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
