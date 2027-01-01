from typing import Any

import pytest
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.arrays.cdf import CDFArray
from artifact_core.table_comparison._artifacts.arrays.correlations import (
    CorrelationHeatmapJuxtapositionArray,
)
from artifact_core.table_comparison._artifacts.arrays.descriptive_stats import (
    DescriptiveStatsAlignmentArray,
    FirstQuartileAlignmentArray,
    MaxAlignmentArray,
    MeanAlignmentArray,
    MedianAlignmentArray,
    MinAlignmentArray,
    STDAlignmentArray,
    ThirdQuartileAlignmentArray,
    VarianceAlignmentArray,
)
from artifact_core.table_comparison._artifacts.arrays.pca import (
    PCAJuxtapositionArray,
)
from artifact_core.table_comparison._artifacts.arrays.pdf import PDFArray
from artifact_core.table_comparison._artifacts.arrays.truncated_svd import (
    TruncatedSVDJuxtapositionArray,
)
from artifact_core.table_comparison._artifacts.arrays.tsne import (
    TSNEJuxtapositionArray,
)
from artifact_core.table_comparison._artifacts.base import (
    TableComparisonArray,
)
from artifact_core.table_comparison._registries.arrays import TableComparisonArrayRegistry
from artifact_core.table_comparison._types.arrays import (
    TableComparisonArrays,
    TableComparisonArrayType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (TableComparisonArrays.PDF, PDFArray),
        (TableComparisonArrays.CDF, CDFArray),
        (TableComparisonArrays.DESCRIPTIVE_STATS_ALIGNMENT, DescriptiveStatsAlignmentArray),
        (TableComparisonArrays.MEAN_ALIGNMENT, MeanAlignmentArray),
        (TableComparisonArrays.STD_ALIGNMENT, STDAlignmentArray),
        (TableComparisonArrays.VARIANCE_ALIGNMENT, VarianceAlignmentArray),
        (TableComparisonArrays.MEDIAN_ALIGNMENT, MedianAlignmentArray),
        (TableComparisonArrays.FIRST_QUARTILE_ALIGNMENT, FirstQuartileAlignmentArray),
        (TableComparisonArrays.THIRD_QUARTILE_ALIGNMENT, ThirdQuartileAlignmentArray),
        (TableComparisonArrays.MIN_ALIGNMENT, MinAlignmentArray),
        (TableComparisonArrays.MAX_ALIGNMENT, MaxAlignmentArray),
        (
            TableComparisonArrays.CORRELATION_HEATMAP_JUXTAPOSITION,
            CorrelationHeatmapJuxtapositionArray,
        ),
        (TableComparisonArrays.PCA_JUXTAPOSITION, PCAJuxtapositionArray),
        (TableComparisonArrays.TRUNCATED_SVD_JUXTAPOSITION, TruncatedSVDJuxtapositionArray),
        (TableComparisonArrays.TSNE_JUXTAPOSITION, TSNEJuxtapositionArray),
    ],
)
def test_get(
    resource_spec: TabularDataSpecProtocol,
    artifact_type: TableComparisonArrayType[Any],
    artifact_class: type[TableComparisonArray],
) -> None:
    artifact = TableComparisonArrayRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
