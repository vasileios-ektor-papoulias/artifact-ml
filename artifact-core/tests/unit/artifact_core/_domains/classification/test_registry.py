from typing import Any

import pytest
from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.typing.artifact_result import Score

from tests._support.classification.artifacts.scores.dummy import DummyClassificationScore
from tests._support.classification.hyperparams.scores import DummyClassificationScoreHyperparams
from tests._support.classification.registries.base import DummyClassificationRegistry
from tests._support.classification.registries.scores import (
    DummyClassificationScoreRegistry,
)
from tests._support.classification.resource_spec import DummyClassSpec
from tests._support.classification.types.scores import (
    DummyClassificationScores,
    DummyClassificationScoreType,
)


@pytest.mark.parametrize(
    "artifact_registry, artifact_type, resource_spec, "
    + "expected_artifact_class, expected_hyperparams",
    [
        (
            DummyClassificationScoreRegistry,
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            DummyClassificationScore,
            DummyClassificationScoreHyperparams(weight=1.0),
        ),
        (
            DummyClassificationScoreRegistry,
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["a", "b", "c"], label_name="label"),
            DummyClassificationScore,
            DummyClassificationScoreHyperparams(weight=1.0),
        ),
    ],
)
def test_get(
    artifact_registry: type[DummyClassificationRegistry[Score]],
    artifact_type: DummyClassificationScoreType[Any],
    resource_spec: DummyClassSpec,
    expected_artifact_class: type,
    expected_hyperparams: ArtifactHyperparams,
) -> None:
    artifact = artifact_registry.get(artifact_type=artifact_type, resource_spec=resource_spec)
    assert isinstance(artifact, expected_artifact_class)
    assert artifact.resource_spec == resource_spec
    assert artifact.hyperparams == expected_hyperparams
