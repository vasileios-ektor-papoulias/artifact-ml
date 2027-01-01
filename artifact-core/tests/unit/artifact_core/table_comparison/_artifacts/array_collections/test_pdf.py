import numpy as np
import pandas as pd
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS
from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.pdf.calculator import (
    TabularPDFCalculator,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.array_collections.pdf import (
    PDFArrays,
)
from pytest_mock import MockerFixture


def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
) -> None:
    fake_arrays: ArrayCollection = {
        "cts_1": np.array([[1.0, 2.0]]),
        "cts_2": np.array([[1.0, 2.0]]),
        "cat_1": np.array([[1.0, 2.0]]),
        "cat_2": np.array([[1.0, 2.0]]),
    }
    patch_compute = mocker.patch.object(
        target=TabularPDFCalculator,
        attribute="compute_collection",
        return_value=fake_arrays,
    )
    artifact = PDFArrays(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        seq_datasets=mocker.ANY,
        cts_features=resource_spec.cts_features,
        cat_features=resource_spec.cat_features,
        features_order=resource_spec.features,
        cat_unique_map=resource_spec.cat_unique_map,
    )
    _, kwargs = patch_compute.call_args
    passed_real, passed_synthetic = kwargs["seq_datasets"]
    pd.testing.assert_frame_equal(passed_real, df_real)
    pd.testing.assert_frame_equal(passed_synthetic, df_synthetic)
    assert result == fake_arrays
