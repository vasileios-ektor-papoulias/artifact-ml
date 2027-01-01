import pytest
from artifact_core._domains.dataset_comparison.artifact import DatasetComparisonArtifactResources

from tests._support.dataset_comparison.artifacts.scores.dummy import DummyDatasetComparisonScore
from tests._support.dataset_comparison.hyperparams.scores import (
    DummyDatasetComparisonScoreHyperparams,
)
from tests._support.dataset_comparison.resource_spec import DummyDatasetSpec
from tests._support.dataset_comparison.resources import DummyDataset

DummyDatasetComparisonArtifactResources = DatasetComparisonArtifactResources[DummyDataset]


@pytest.mark.parametrize(
    "hyperparams, resource_spec, artifact_resources, expected",
    [
        (
            DummyDatasetComparisonScoreHyperparams(adjust_scale=True),
            DummyDatasetSpec(scale=1),
            DummyDatasetComparisonArtifactResources(
                dataset_real=DummyDataset(x=1.0), dataset_synthetic=DummyDataset(x=1.0)
            ),
            0,
        ),
        (
            DummyDatasetComparisonScoreHyperparams(adjust_scale=True),
            DummyDatasetSpec(scale=2),
            DummyDatasetComparisonArtifactResources(
                dataset_real=DummyDataset(x=1.0), dataset_synthetic=DummyDataset(x=1.0)
            ),
            0,
        ),
        (
            DummyDatasetComparisonScoreHyperparams(adjust_scale=True),
            DummyDatasetSpec(scale=2),
            DummyDatasetComparisonArtifactResources(
                dataset_real=DummyDataset(x=3.0), dataset_synthetic=DummyDataset(x=1.0)
            ),
            4,
        ),
        (
            DummyDatasetComparisonScoreHyperparams(adjust_scale=False),
            DummyDatasetSpec(scale=2),
            DummyDatasetComparisonArtifactResources(
                dataset_real=DummyDataset(x=5.0), dataset_synthetic=DummyDataset(x=2.0)
            ),
            3,
        ),
    ],
)
def test_compute(
    hyperparams: DummyDatasetComparisonScoreHyperparams,
    resource_spec: DummyDatasetSpec,
    artifact_resources: DummyDatasetComparisonArtifactResources,
    expected: float,
) -> None:
    artifact = DummyDatasetComparisonScore(resource_spec=resource_spec, hyperparams=hyperparams)
    result = artifact.compute(resources=artifact_resources)
    assert result == expected


@pytest.mark.parametrize(
    "hyperparams, resource_spec, artifact_resources",
    [
        (
            DummyDatasetComparisonScoreHyperparams(adjust_scale=True),
            DummyDatasetSpec(scale=1),
            DummyDatasetComparisonArtifactResources(
                dataset_real=DummyDataset(x=1), dataset_synthetic=DummyDataset(x=1.0)
            ),
        ),
        (
            DummyDatasetComparisonScoreHyperparams(adjust_scale=True),
            DummyDatasetSpec(scale=1),
            DummyDatasetComparisonArtifactResources(
                dataset_real=DummyDataset(x=1.0), dataset_synthetic=DummyDataset(x=1)
            ),
        ),
        (
            DummyDatasetComparisonScoreHyperparams(adjust_scale=True),
            DummyDatasetSpec(scale=1),
            DummyDatasetComparisonArtifactResources(
                dataset_real=DummyDataset(x="invalid"), dataset_synthetic=DummyDataset(x="invalid")
            ),
        ),
        (
            DummyDatasetComparisonScoreHyperparams(adjust_scale=True),
            DummyDatasetSpec(scale=2),
            DummyDatasetComparisonArtifactResources(
                dataset_real=DummyDataset(x="invalid"), dataset_synthetic=DummyDataset(x=1.0)
            ),
        ),
    ],
)
def test_compute_invalid_data(
    hyperparams: DummyDatasetComparisonScoreHyperparams,
    resource_spec: DummyDatasetSpec,
    artifact_resources: DummyDatasetComparisonArtifactResources,
) -> None:
    artifact = DummyDatasetComparisonScore(resource_spec=resource_spec, hyperparams=hyperparams)
    with pytest.raises(ValueError, match="Invalid Data: expected float, got"):
        artifact.compute(resources=artifact_resources)
