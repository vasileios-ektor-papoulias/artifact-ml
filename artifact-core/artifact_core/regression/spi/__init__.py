from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.base import (
    RegressionArray,
    RegressionArrayCollection,
    RegressionArtifact,
    RegressionPlot,
    RegressionPlotCollection,
    RegressionScore,
    RegressionScoreCollection,
)
from artifact_core.regression._registries.array_collections import RegressionArrayCollectionRegistry
from artifact_core.regression._registries.arrays import RegressionArrayRegistry
from artifact_core.regression._registries.plot_collections import RegressionPlotCollectionRegistry
from artifact_core.regression._registries.plots import RegressionPlotRegistry
from artifact_core.regression._registries.score_collections import RegressionScoreCollectionRegistry
from artifact_core.regression._registries.scores import RegressionScoreRegistry
from artifact_core.regression._resources import (
    RegressionArtifactResources,
    RegressionArtifactResourcesBase,
)

__all__ = [
    "TargetSpecProtocol",
    "RegressionArray",
    "RegressionArrayCollection",
    "RegressionArtifact",
    "RegressionPlot",
    "RegressionPlotCollection",
    "RegressionScore",
    "RegressionScoreCollection",
    "RegressionArrayCollectionRegistry",
    "RegressionArrayRegistry",
    "RegressionPlotCollectionRegistry",
    "RegressionPlotRegistry",
    "RegressionScoreCollectionRegistry",
    "RegressionScoreRegistry",
    "RegressionArtifactResources",
    "RegressionArtifactResourcesBase",
]
