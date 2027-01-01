from typing import Any

import pytest
from artifact_core._base.orchestration.registry import ArtifactRegistry
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._engine.engine import MulticlassClassificationEngine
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
)
from artifact_core.multiclass_classification._types.array_collections import (
    MulticlassClassificationArrayCollections,
)
from artifact_core.multiclass_classification._types.arrays import MulticlassClassificationArrays
from artifact_core.multiclass_classification._types.plot_collections import (
    MulticlassClassificationPlotCollections,
)
from artifact_core.multiclass_classification._types.plots import MulticlassClassificationPlots
from artifact_core.multiclass_classification._types.score_collections import (
    MulticlassClassificationScoreCollections,
)
from artifact_core.multiclass_classification._types.scores import MulticlassClassificationScores
from pytest_mock import MockerFixture

LABELS: dict[str, Any] = {"true": {0: "A", 1: "B"}, "predicted": {0: "A", 1: "C"}}


@pytest.mark.parametrize("probs", [None, {0: [0.6, 0.3, 0.1], 1: [0.2, 0.3, 0.5]}])
@pytest.mark.parametrize("hyperparams", [None, "hyperparams"])
@pytest.mark.parametrize(
    "modality, artifact_type, registry",
    [
        ("score", MulticlassClassificationScores.ACCURACY, MulticlassClassificationScoreRegistry),
        (
            "array",
            MulticlassClassificationArrays.CONFUSION_MATRIX,
            MulticlassClassificationArrayRegistry,
        ),
        (
            "plot",
            MulticlassClassificationPlots.CONFUSION_MATRIX_PLOT,
            MulticlassClassificationPlotRegistry,
        ),
        (
            "score_collection",
            MulticlassClassificationScoreCollections.PRECISION_BY_CLASS,
            MulticlassClassificationScoreCollectionRegistry,
        ),
        (
            "array_collection",
            MulticlassClassificationArrayCollections.ROC_CURVES,
            MulticlassClassificationArrayCollectionRegistry,
        ),
        (
            "plot_collection",
            MulticlassClassificationPlotCollections.PR_CURVES,
            MulticlassClassificationPlotCollectionRegistry,
        ),
    ],
)
def test_produce(
    mocker: MockerFixture,
    resource_spec: ClassSpecProtocol,
    modality: str,
    artifact_type: ArtifactType[Any, Any, Any],
    registry: type[ArtifactRegistry[Any, Any, Any]],
    hyperparams: Any,  # handed on as it is
    probs: dict[int, list[float]] | None,
) -> None:
    artifact = mocker.Mock()
    get = mocker.patch.object(target=registry, attribute="get", return_value=artifact)
    engine = MulticlassClassificationEngine.build(resource_spec=resource_spec)
    produce = getattr(engine, f"produce_multiclass_classification_{modality}")
    result = produce(
        **{f"{modality}_type": artifact_type}, **LABELS, probs=probs, hyperparams=hyperparams
    )
    assert result is artifact.compute.return_value
    get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=hyperparams
    )
    resources = artifact.compute.call_args.kwargs["resources"]
    expected = MulticlassClassificationArtifactResources.from_spec(
        class_spec=resource_spec, **LABELS, probs=probs
    )
    assert resources.serialize() == expected.serialize()
