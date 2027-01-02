import numpy as np
import pandas as pd
import pytest
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.projections.truncated_svd import (
    TruncatedSVDHyperparams,
    TruncatedSVDProjector,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.arrays.truncated_svd import (
    TruncatedSVDJuxtapositionArray,
)
from artifact_core.table_comparison._hyperparams.plots.truncated_svd import (
    TruncatedSVDJuxtapositionPlotHyperparams,
)
from pytest_mock import MockerFixture


@pytest.fixture
def hyperparams() -> TruncatedSVDJuxtapositionPlotHyperparams:
    hyperparams = TruncatedSVDJuxtapositionPlotHyperparams(use_categorical=False)
    return hyperparams


def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    hyperparams: TruncatedSVDJuxtapositionPlotHyperparams,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    mock_proj = mocker.Mock()
    mock_proj.compute_juxtaposition.return_value = fake_array
    patch_build = mocker.patch.object(
        target=TruncatedSVDProjector,
        attribute="build",
        return_value=mock_proj,
    )
    artifact = TruncatedSVDJuxtapositionArray(
        resource_spec=resource_spec,
        hyperparams=hyperparams,
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
    )
    result = artifact.compute(resources=resources)
    patch_build.assert_called_once_with(
        cat_features=resource_spec.cat_features,
        cts_features=resource_spec.cts_features,
        projector_config=mocker.ANY,
    )
    _, build_kwargs = patch_build.call_args
    assert isinstance(build_kwargs["projector_config"], TruncatedSVDHyperparams)
    assert build_kwargs["projector_config"].use_categorical == hyperparams.use_categorical
    mock_proj.compute_juxtaposition.assert_called_once()
    _, juxtaposition_kwargs = mock_proj.compute_juxtaposition.call_args
    pd.testing.assert_frame_equal(juxtaposition_kwargs["dataset_real"], df_real)
    pd.testing.assert_frame_equal(juxtaposition_kwargs["dataset_synthetic"], df_synthetic)
    assert result is fake_array
