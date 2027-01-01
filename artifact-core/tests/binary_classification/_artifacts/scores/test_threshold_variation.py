from collections.abc import Hashable

import pytest
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS, NoArtifactHyperparams
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationScore
from artifact_core.binary_classification._artifacts.scores.threshold_variation import (
    PRAUCScore,
    ROCAUCScore,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources


@pytest.mark.unit
@pytest.mark.parametrize("artifact_class, expected", [(ROCAUCScore, 5 / 6), (PRAUCScore, 11 / 12)])
def test_compute_ranks_by_probability(
    resource_spec: BinaryClassSpecProtocol,
    artifact_class: type[BinaryClassificationScore[NoArtifactHyperparams]],
    expected: float,
):
    true: dict[Hashable, str] = {
        0: "positive",
        1: "positive",
        2: "negative",
        3: "positive",
        4: "negative",
    }
    predicted: dict[Hashable, str] = {
        0: "positive",
        1: "positive",
        2: "positive",
        3: "negative",
        4: "negative",
    }
    probs_pos: dict[Hashable, float] = {0: 0.9, 1: 0.8, 2: 0.5, 3: 0.4, 4: 0.1}
    resources = BinaryClassificationArtifactResources.from_spec(
        class_spec=resource_spec, true=true, predicted=predicted, probs_pos=probs_pos
    )
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    assert artifact.compute(resources=resources) == pytest.approx(expected)
