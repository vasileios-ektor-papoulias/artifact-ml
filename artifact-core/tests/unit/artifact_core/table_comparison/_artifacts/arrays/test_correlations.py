import numpy as np
import pandas as pd
import pytest
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CategoricalAssociationType,
    ContinuousAssociationType,
    CorrelationCalculator,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.arrays.correlations import (
    CorrelationHeatmapJuxtapositionArray,
)
from artifact_core.table_comparison._hyperparams.plots.correlations import (
    CorrelationHeatmapJuxtapositionPlotHyperparams,
)
from pytest_mock import MockerFixture


@pytest.fixture
def hyperparams() -> CorrelationHeatmapJuxtapositionPlotHyperparams:
    hyperparams = CorrelationHeatmapJuxtapositionPlotHyperparams(
        categorical_association_type=CategoricalAssociationType.THEILS_U,
        continuous_association_type=ContinuousAssociationType.KENDALL,
    )
    return hyperparams


def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    hyperparams: CorrelationHeatmapJuxtapositionPlotHyperparams,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    patch_compute = mocker.patch.object(
        target=CorrelationCalculator,
        attribute="compute_juxtaposition",
        return_value=fake_array,
    )
    artifact = CorrelationHeatmapJuxtapositionArray(
        resource_spec=resource_spec,
        hyperparams=hyperparams,
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )

    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        categorical_correlation_type=hyperparams.categorical_association_type,
        continuous_correlation_type=hyperparams.continuous_association_type,
        dataset_real=mocker.ANY,
        dataset_synthetic=mocker.ANY,
        cat_features=resource_spec.cat_features,
    )
    _, kwargs = patch_compute.call_args
    pd.testing.assert_frame_equal(kwargs["dataset_real"], df_real)
    pd.testing.assert_frame_equal(kwargs["dataset_synthetic"], df_synthetic)
    assert result is fake_array
