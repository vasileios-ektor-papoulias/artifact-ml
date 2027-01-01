import numpy as np
import pandas as pd
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.cdf.calculator import (
    TabularCDFCalculator,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.arrays.cdf import (
    CDFArray,
)
from pytest_mock import MockerFixture


def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    patch_compute_combined = mocker.patch.object(
        target=TabularCDFCalculator,
        attribute="compute_combined",
        return_value=fake_array,
    )
    artifact = CDFArray(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    result = artifact.compute(resources=resources)
    patch_compute_combined.assert_called_once_with(
        seq_datasets=mocker.ANY,
        features_order=resource_spec.features,
        cts_features=resource_spec.cts_features,
    )
    _, kwargs = patch_compute_combined.call_args
    passed_real, passed_synthetic = kwargs["seq_datasets"]
    pd.testing.assert_frame_equal(passed_real, df_real)
    pd.testing.assert_frame_equal(passed_synthetic, df_synthetic)
    assert result is fake_array
