import pytest
from artifact_core._libs.artifacts.binary_classification.threshold_variation.calculator import (
    ThresholdVariationMetric,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core.binary_classification._artifacts.score_collections.threshold_variation import (
    ThresholdVariationScores,
)
from artifact_core.binary_classification._hyperparams.score_collections import (
    ThresholdVariationScoresHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources


@pytest.mark.unit
def test_compute(
    resource_spec: BinaryClassSpecProtocol, resources: BinaryClassificationArtifactResources
):
    hyperparams = ThresholdVariationScoresHyperparams(metric_types=list(ThresholdVariationMetric))
    artifact = ThresholdVariationScores(resource_spec=resource_spec, hyperparams=hyperparams)
    result = artifact.compute(resources=resources)
    assert result == pytest.approx({"ROC_AUC": 1.0, "PR_AUC": 1.0})
