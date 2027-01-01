from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core.multiclass_classification._engine.engine import MulticlassClassificationEngine
from artifact_core.multiclass_classification._types.array_collections import (
    MulticlassClassificationArrayCollections,
    MulticlassClassificationArrayCollectionType,
)
from artifact_core.multiclass_classification._types.arrays import (
    MulticlassClassificationArrays,
    MulticlassClassificationArrayType,
)
from artifact_core.multiclass_classification._types.plot_collections import (
    MulticlassClassificationPlotCollections,
    MulticlassClassificationPlotCollectionType,
)
from artifact_core.multiclass_classification._types.plots import (
    MulticlassClassificationPlots,
    MulticlassClassificationPlotType,
)
from artifact_core.multiclass_classification._types.score_collections import (
    MulticlassClassificationScoreCollections,
    MulticlassClassificationScoreCollectionType,
)
from artifact_core.multiclass_classification._types.scores import (
    MulticlassClassificationScores,
    MulticlassClassificationScoreType,
)

__all__ = [
    "ClassSpec",
    "MulticlassClassificationEngine",
    "MulticlassClassificationArrayCollectionType",
    "MulticlassClassificationArrayCollections",
    "MulticlassClassificationArrayType",
    "MulticlassClassificationArrays",
    "MulticlassClassificationPlotCollectionType",
    "MulticlassClassificationPlotCollections",
    "MulticlassClassificationPlotType",
    "MulticlassClassificationPlots",
    "MulticlassClassificationScoreCollectionType",
    "MulticlassClassificationScoreCollections",
    "MulticlassClassificationScoreType",
    "MulticlassClassificationScores",
]


def _init_toolkit():
    from artifact_core._bootstrap.primitives.domain_toolkit import DomainToolkit
    from artifact_core._bootstrap.toolkit_initializer import ToolkitInitializer

    ToolkitInitializer.init_toolkit(domain_toolkit=DomainToolkit.MULTICLASS_CLASSIFICATION)


_init_toolkit()
del _init_toolkit
