import numpy as np
import pandas as pd
import pytest
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.projections.tsne import (
    TSNEHyperparams,
    TSNEProjector,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.arrays.tsne import TSNEJuxtapositionArray
from artifact_core.table_comparison._hyperparams.plots.tsne import TSNEJuxtapositionPlotHyperparams
from pytest_mock import MockerFixture


@pytest.fixture
def hyperparams() -> TSNEJuxtapositionPlotHyperparams:
    hyperparams = TSNEJuxtapositionPlotHyperparams(
        use_categorical=False, perplexity=5.0, learning_rate=50.0, max_iter=300, random_state=7
    )
    return hyperparams


def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    hyperparams: TSNEJuxtapositionPlotHyperparams,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    mock_proj = mocker.Mock()
    mock_proj.compute_juxtaposition.return_value = fake_array
    patch_build = mocker.patch.object(
        target=TSNEProjector,
        attribute="build",
        return_value=mock_proj,
    )
    artifact = TSNEJuxtapositionArray(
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
    assert isinstance(build_kwargs["projector_config"], TSNEHyperparams)
    assert build_kwargs["projector_config"].use_categorical == hyperparams.use_categorical
    assert build_kwargs["projector_config"].perplexity == hyperparams.perplexity
    assert build_kwargs["projector_config"].learning_rate == hyperparams.learning_rate
    assert build_kwargs["projector_config"].max_iter == hyperparams.max_iter
    assert build_kwargs["projector_config"].random_state == hyperparams.random_state
    mock_proj.compute_juxtaposition.assert_called_once()
    _, juxtaposition_kwargs = mock_proj.compute_juxtaposition.call_args
    pd.testing.assert_frame_equal(juxtaposition_kwargs["dataset_real"], df_real)
    pd.testing.assert_frame_equal(juxtaposition_kwargs["dataset_synthetic"], df_synthetic)
    assert result is fake_array
