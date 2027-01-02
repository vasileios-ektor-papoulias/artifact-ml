import numpy as np
import pandas as pd
import pytest
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CategoricalAssociationType,
    ContinuousAssociationType,
    CorrelationCalculator,
    CorrelationPanel,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.array_collections.correlations import (
    CorrelationHeatmapArrays,
)
from artifact_core.table_comparison._hyperparams.plot_collections.correlations import (
    CorrelationHeatmapsHyperparams,
)
from pytest_mock import MockerFixture


@pytest.fixture
def hyperparams() -> CorrelationHeatmapsHyperparams:
    return CorrelationHeatmapsHyperparams(
        categorical_association_type=CategoricalAssociationType.THEILS_U,
        continuous_association_type=ContinuousAssociationType.KENDALL,
    )


def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    hyperparams: CorrelationHeatmapsHyperparams,
) -> None:
    fake_arrays = {
        CorrelationPanel.REAL: np.array([[1.0, 2.0]]),
        CorrelationPanel.SYNTHETIC: np.array([[3.0, 4.0]]),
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
        categorical_correlation_type=CategoricalAssociationType.THEILS_U,
        continuous_correlation_type=ContinuousAssociationType.KENDALL,
        dataset_real=mocker.ANY,
        dataset_synthetic=mocker.ANY,
        cat_features=resource_spec.cat_features,
    )
    _, kwargs = patch_compute.call_args
    pd.testing.assert_frame_equal(kwargs["dataset_real"], df_real)
    pd.testing.assert_frame_equal(kwargs["dataset_synthetic"], df_synthetic)
    assert result == {
        "Real": fake_arrays[CorrelationPanel.REAL],
        "Synthetic": fake_arrays[CorrelationPanel.SYNTHETIC],
    }
