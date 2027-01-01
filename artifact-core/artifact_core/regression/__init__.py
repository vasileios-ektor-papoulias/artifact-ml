from artifact_core._libs.resource_specs.regression.spec import TargetSpec
from artifact_core.regression._engine.engine import RegressionEngine
from artifact_core.regression._types.array_collections import (
    RegressionArrayCollections,
    RegressionArrayCollectionType,
)
from artifact_core.regression._types.arrays import (
    RegressionArrays,
    RegressionArrayType,
)
from artifact_core.regression._types.plot_collections import (
    RegressionPlotCollections,
    RegressionPlotCollectionType,
)
from artifact_core.regression._types.plots import (
    RegressionPlots,
    RegressionPlotType,
)
from artifact_core.regression._types.score_collections import (
    RegressionScoreCollections,
    RegressionScoreCollectionType,
)
from artifact_core.regression._types.scores import (
    RegressionScores,
    RegressionScoreType,
)

__all__ = [
    "TargetSpec",
    "RegressionEngine",
    "RegressionArrayCollectionType",
    "RegressionArrayCollections",
    "RegressionArrayType",
    "RegressionArrays",
    "RegressionPlotCollectionType",
    "RegressionPlotCollections",
    "RegressionPlotType",
    "RegressionPlots",
    "RegressionScoreCollectionType",
    "RegressionScoreCollections",
    "RegressionScoreType",
    "RegressionScores",
]


def _init_toolkit():
    from artifact_core._bootstrap.primitives.domain_toolkit import DomainToolkit
    from artifact_core._bootstrap.toolkit_initializer import ToolkitInitializer

    ToolkitInitializer.init_toolkit(domain_toolkit=DomainToolkit.REGRESSION)


_init_toolkit()
del _init_toolkit
