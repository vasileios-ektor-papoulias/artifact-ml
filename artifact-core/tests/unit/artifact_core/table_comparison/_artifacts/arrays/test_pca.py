import numpy as np
import pandas as pd
import pytest
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.projections.pca import (
    PCAHyperparams,
    PCAProjector,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.arrays.pca import PCAJuxtapositionArray
from artifact_core.table_comparison._hyperparams.plots.pca import PCAJuxtapositionPlotHyperparams
from pytest_mock import MockerFixture


@pytest.fixture
def hyperparams() -> PCAJuxtapositionPlotHyperparams:
    hyperparams = PCAJuxtapositionPlotHyperparams(use_categorical=False)
    return hyperparams


def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    hyperparams: PCAJuxtapositionPlotHyperparams,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    mock_projector = mocker.Mock()
    mock_projector.compute_juxtaposition.return_value = fake_array
    patch_build = mocker.patch.object(
        target=PCAProjector, attribute="build", return_value=mock_projector
    )
    artifact = PCAJuxtapositionArray(
        resource_spec=resource_spec,
        hyperparams=hyperparams,
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    result = artifact.compute(resources=resources)
    patch_build.assert_called_once_with(
        cat_features=resource_spec.cat_features,
        cts_features=resource_spec.cts_features,
        projector_config=mocker.ANY,
    )
    _, kwargs = patch_build.call_args
    assert isinstance(kwargs["projector_config"], PCAHyperparams)
    assert kwargs["projector_config"].use_categorical == hyperparams.use_categorical
    mock_projector.compute_juxtaposition.assert_called_once()
    _, kwargs = mock_projector.compute_juxtaposition.call_args
    pd.testing.assert_frame_equal(kwargs["dataset_real"], df_real)
    pd.testing.assert_frame_equal(kwargs["dataset_synthetic"], df_synthetic)
    assert result is fake_array
