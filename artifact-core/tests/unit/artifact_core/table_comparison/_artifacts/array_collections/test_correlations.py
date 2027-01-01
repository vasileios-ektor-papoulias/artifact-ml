import numpy as np
import pandas as pd
import pytest
from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CategoricalAssociationType,
    ContinuousAssociationType,
    CorrelationCalculator,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.array_collections.correlations import (
    CorrelationHeatmapArrays,
    CorrelationHeatmapsHyperparams,
)
from pytest_mock import MockerFixture


@pytest.fixture
def hyperparams() -> CorrelationHeatmapsHyperparams:
    return CorrelationHeatmapsHyperparams(
        categorical_association_type=CategoricalAssociationType.CRAMERS_V,
        continuous_association_type=ContinuousAssociationType.PEARSON,
    )


def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    hyperparams: CorrelationHeatmapsHyperparams,
) -> None:
    fake_arrays: ArrayCollection = {
        "cts_1": np.array([[1.0, 2.0]]),
        "cts_2": np.array([[1.0, 2.0]]),
        "cat_1": np.array([[1.0, 2.0]]),
        "cat_2": np.array([[1.0, 2.0]]),
    }
    patch_compute = mocker.patch.object(
        target=CorrelationCalculator,
        attribute="compute_collection",
        return_value=fake_arrays,
    )
    artifact = CorrelationHeatmapArrays(resource_spec=resource_spec, hyperparams=hyperparams)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        categorical_correlation_type=CategoricalAssociationType.CRAMERS_V,
        continuous_correlation_type=ContinuousAssociationType.PEARSON,
        dataset_real=mocker.ANY,
        dataset_synthetic=mocker.ANY,
        cat_features=resource_spec.cat_features,
    )
    _, kwargs = patch_compute.call_args
    pd.testing.assert_frame_equal(kwargs["dataset_real"], df_real)
    pd.testing.assert_frame_equal(kwargs["dataset_synthetic"], df_synthetic)
    assert result == fake_arrays
