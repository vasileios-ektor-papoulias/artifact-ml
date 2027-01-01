from typing import Any

import pytest
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.base import RegressionScoreCollection
from artifact_core.regression._artifacts.score_collections.residuals import (
    AbsoluteErrorQuantiles,
    MAEByTrueValueBin,
    ResidualStats,
)
from artifact_core.regression._registries.score_collections import RegressionScoreCollectionRegistry
from artifact_core.regression._types.score_collections import (
    RegressionScoreCollections,
    RegressionScoreCollectionType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (RegressionScoreCollections.RESIDUAL_STATS, ResidualStats),
        (RegressionScoreCollections.ABSOLUTE_ERROR_QUANTILES, AbsoluteErrorQuantiles),
        (RegressionScoreCollections.MAE_BY_TRUE_VALUE_BIN, MAEByTrueValueBin),
    ],
)
def test_get(
    resource_spec: TargetSpecProtocol,
    artifact_type: RegressionScoreCollectionType[Any],
    artifact_class: type[RegressionScoreCollection],
) -> None:
    artifact = RegressionScoreCollectionRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
