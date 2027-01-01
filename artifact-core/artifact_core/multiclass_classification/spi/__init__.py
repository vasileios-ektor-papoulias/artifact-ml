from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationArray,
    MulticlassClassificationArrayCollection,
    MulticlassClassificationArtifact,
    MulticlassClassificationPlot,
    MulticlassClassificationPlotCollection,
    MulticlassClassificationScore,
    MulticlassClassificationScoreCollection,
)
from artifact_core.multiclass_classification._registries.array_collections import (
    MulticlassClassificationArrayCollectionRegistry,
)
from artifact_core.multiclass_classification._registries.arrays import (
    MulticlassClassificationArrayRegistry,
)
from artifact_core.multiclass_classification._registries.plot_collections import (
    MulticlassClassificationPlotCollectionRegistry,
)
from artifact_core.multiclass_classification._registries.plots import (
    MulticlassClassificationPlotRegistry,
)
from artifact_core.multiclass_classification._registries.score_collections import (
    MulticlassClassificationScoreCollectionRegistry,
)
from artifact_core.multiclass_classification._registries.scores import (
    MulticlassClassificationScoreRegistry,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
    MulticlassClassificationArtifactResourcesBase,
)

__all__ = [
    "ClassSpecProtocol",
    "MulticlassClassificationArray",
    "MulticlassClassificationArrayCollection",
    "MulticlassClassificationArtifact",
    "MulticlassClassificationPlot",
    "MulticlassClassificationPlotCollection",
    "MulticlassClassificationScore",
    "MulticlassClassificationScoreCollection",
    "MulticlassClassificationArrayCollectionRegistry",
    "MulticlassClassificationArrayRegistry",
    "MulticlassClassificationPlotCollectionRegistry",
    "MulticlassClassificationPlotRegistry",
    "MulticlassClassificationScoreCollectionRegistry",
    "MulticlassClassificationScoreRegistry",
    "MulticlassClassificationArtifactResources",
    "MulticlassClassificationArtifactResourcesBase",
]
