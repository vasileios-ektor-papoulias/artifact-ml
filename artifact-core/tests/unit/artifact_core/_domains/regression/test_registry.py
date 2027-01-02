from typing import Any

import pytest
from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.typing.artifact_result import Score

from tests._support.regression.artifacts.scores.dummy import DummyRegressionScore
from tests._support.regression.hyperparams.scores import DummyRegressionScoreHyperparams
from tests._support.regression.registries.base import DummyRegressionRegistry
from tests._support.regression.registries.scores import (
    DummyRegressionScoreRegistry,
)
from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.types.scores import (
    DummyRegressionScores,
    DummyRegressionScoreType,
)


@pytest.mark.parametrize(
    "artifact_registry, artifact_type, resource_spec, "
    + "expected_artifact_class, expected_hyperparams",
    [
        (
            DummyRegressionScoreRegistry,
            DummyRegressionScores.DUMMY_SCORE,
            DummyTargetSpec(target_name="target"),
            DummyRegressionScore,
            DummyRegressionScoreHyperparams(weight=1.0),
        ),
        (
            DummyRegressionScoreRegistry,
            DummyRegressionScores.DUMMY_SCORE,
            DummyTargetSpec(target_name="label"),
            DummyRegressionScore,
            DummyRegressionScoreHyperparams(weight=1.0),
        ),
    ],
)
def test_get(
    artifact_registry: type[DummyRegressionRegistry[Score]],
    artifact_type: DummyRegressionScoreType[Any],
    resource_spec: DummyTargetSpec,
    expected_artifact_class: type,
    expected_hyperparams: ArtifactHyperparams,
) -> None:
    artifact = artifact_registry.get(artifact_type=artifact_type, resource_spec=resource_spec)
    assert isinstance(artifact, expected_artifact_class)
    assert artifact.resource_spec == resource_spec
    assert artifact.hyperparams == expected_hyperparams
