from typing import Any

import pytest
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.array_collections.cdf import CDFArrays
from artifact_core.table_comparison._artifacts.array_collections.correlations import (
    CorrelationHeatmapArrays,
)
from artifact_core.table_comparison._artifacts.array_collections.descriptive_stats import (
    FirstQuartileJuxtapositionArrays,
    MaxJuxtapositionArrays,
    MeanJuxtapositionArrays,
    MedianJuxtapositionArrays,
    MinJuxtapositionArrays,
    STDJuxtapositionArrays,
    ThirdQuartileJuxtapositionArrays,
    VarianceJuxtapositionArrays,
)
from artifact_core.table_comparison._artifacts.array_collections.pdf import PDFArrays
from artifact_core.table_comparison._artifacts.base import (
    TableComparisonArrayCollection,
)
from artifact_core.table_comparison._registries.array_collections import (
    TableComparisonArrayCollectionRegistry,
)
from artifact_core.table_comparison._types.array_collections import (
    TableComparisonArrayCollections,
    TableComparisonArrayCollectionType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (TableComparisonArrayCollections.PDF, PDFArrays),
        (TableComparisonArrayCollections.CDF, CDFArrays),
        (TableComparisonArrayCollections.CORRELATION_HEATMAPS, CorrelationHeatmapArrays),
        (TableComparisonArrayCollections.MEAN_JUXTAPOSITION, MeanJuxtapositionArrays),
        (TableComparisonArrayCollections.STD_JUXTAPOSITION, STDJuxtapositionArrays),
        (TableComparisonArrayCollections.VARIANCE_JUXTAPOSITION, VarianceJuxtapositionArrays),
        (TableComparisonArrayCollections.MEDIAN_JUXTAPOSITION, MedianJuxtapositionArrays),
        (
            TableComparisonArrayCollections.FIRST_QUARTILE_JUXTAPOSITION,
            FirstQuartileJuxtapositionArrays,
        ),
        (
            TableComparisonArrayCollections.THIRD_QUARTILE_JUXTAPOSITION,
            ThirdQuartileJuxtapositionArrays,
        ),
        (TableComparisonArrayCollections.MIN_JUXTAPOSITION, MinJuxtapositionArrays),
        (TableComparisonArrayCollections.MAX_JUXTAPOSITION, MaxJuxtapositionArrays),
    ],
)
def test_get(
    resource_spec: TabularDataSpecProtocol,
    artifact_type: TableComparisonArrayCollectionType[Any],
    artifact_class: type[TableComparisonArrayCollection],
) -> None:
    artifact = TableComparisonArrayCollectionRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
