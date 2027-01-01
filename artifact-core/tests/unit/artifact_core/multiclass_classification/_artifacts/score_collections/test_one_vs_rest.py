import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationScoreCollection,
)
from artifact_core.multiclass_classification._artifacts.score_collections.one_vs_rest import (
    PRAUCByClass,
    ROCAUCByClass,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (ROCAUCByClass, {"A": 1, "B": 2 / 3, "C": 1 / 3}),
        (PRAUCByClass, {"A": 1, "B": 1 / 2, "C": 1 / 3}),
    ],
)
def test_compute(
    resource_spec: ClassSpecProtocol,
    resources: MulticlassClassificationArtifactResources,
    artifact_class: type[MulticlassClassificationScoreCollection[NoArtifactHyperparams]],
    expected: dict[str, float],
) -> None:
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NoArtifactHyperparams())
    assert artifact.compute(resources=resources) == pytest.approx(expected)
