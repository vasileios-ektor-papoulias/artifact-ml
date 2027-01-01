from typing import Any

import pytest
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.base import (
    TableComparisonScore,
)
from artifact_core.table_comparison._artifacts.scores.correlation import (
    CorrelationDistanceScore,
)
from artifact_core.table_comparison._artifacts.scores.mean_js import MeanJSDistanceScore
from artifact_core.table_comparison._registries.scores import TableComparisonScoreRegistry
from artifact_core.table_comparison._types.scores import (
    TableComparisonScores,
    TableComparisonScoreType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (TableComparisonScores.MEAN_JS_DISTANCE, MeanJSDistanceScore),
        (TableComparisonScores.CORRELATION_DISTANCE, CorrelationDistanceScore),
    ],
)
def test_get(
    resource_spec: TabularDataSpecProtocol,
    artifact_type: TableComparisonScoreType[Any],
    artifact_class: type[TableComparisonScore],
) -> None:
    artifact = TableComparisonScoreRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
