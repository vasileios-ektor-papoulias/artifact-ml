import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.artifacts.table_comparison.projections.tsne import (
    TSNEHyperparams,
    TSNEProjector,
)
from pytest_mock import MockerFixture
from sklearn.manifold import TSNE


@pytest.mark.parametrize(
    "dataset_dispatcher, projector_config",
    [
        ("dataset_small", TSNEHyperparams(use_categorical=True)),
        ("dataset_small", TSNEHyperparams(use_categorical=False)),
        ("dataset_large", TSNEHyperparams(use_categorical=True)),
        ("dataset_large", TSNEHyperparams(use_categorical=False)),
        ("dataset_mixed", TSNEHyperparams(use_categorical=True)),
        ("dataset_mixed", TSNEHyperparams(use_categorical=False)),
    ],
    indirect=["dataset_dispatcher"],
)
def test_project(
    mocker: MockerFixture,
    dataset_dispatcher: tuple[pd.DataFrame, list[str], list[str]],
    projector_config: TSNEHyperparams,
) -> None:
    df, ls_cat_features, ls_cts_features = dataset_dispatcher
    projector = TSNEProjector.build(
        cat_features=ls_cat_features,
        cts_features=ls_cts_features,
        projector_config=projector_config,
    )
    mock_projection = "mock_projection"
    patcher_pca = mocker.patch.object(
        target=TSNE, attribute="fit_transform", return_value=mock_projection
    )
    result_projection = projector.project(dataset=df)
    patcher_pca.assert_called_once()
    _, kwargs = patcher_pca.call_args
    passed_dataset = kwargs["X"]
    expected_passed_dataset = (
        pd.get_dummies(df, columns=ls_cat_features)
        if projector_config.use_categorical
        else df[ls_cts_features]
    )
    pd.testing.assert_frame_equal(passed_dataset, expected_passed_dataset)
    assert result_projection == mock_projection


def test_project_returns_none_on_missing_values() -> None:
    projector = TSNEProjector.build(cat_features=[], cts_features=["cts_1", "cts_2"])
    dataset = pd.DataFrame({"cts_1": [1.0, None, 3.0], "cts_2": [3.0, 2.0, 1.0]})
    assert projector.project(dataset=dataset) is None


def test_project_comparison_separates_distant_datasets() -> None:
    projector = TSNEProjector.build(
        cat_features=[],
        cts_features=["cts_1", "cts_2"],
        projector_config=TSNEHyperparams(perplexity=5.0),
    )
    dataset_real = pd.DataFrame(
        np.random.default_rng(seed=0).normal(size=(20, 2)), columns=["cts_1", "cts_2"]
    )
    projection_real, projection_synthetic = projector.project_comparison(
        dataset_real=dataset_real, dataset_synthetic=dataset_real + 1000.0
    )
    assert projection_real is not None
    assert projection_synthetic is not None
    assert projection_real.shape == projection_synthetic.shape == (20, 2)
    distance = np.linalg.norm(projection_real.mean(axis=0) - projection_synthetic.mean(axis=0))
    assert distance > projection_real.std() + projection_synthetic.std()


def test_project_comparison_is_repeatable() -> None:
    projector = TSNEProjector.build(
        cat_features=[],
        cts_features=["cts_1", "cts_2"],
        projector_config=TSNEHyperparams(perplexity=5.0),
    )
    dataset = pd.DataFrame(
        np.random.default_rng(seed=0).normal(size=(20, 2)), columns=["cts_1", "cts_2"]
    )
    first = projector.project_comparison(dataset_real=dataset, dataset_synthetic=dataset * 2.0)
    second = projector.project_comparison(dataset_real=dataset, dataset_synthetic=dataset * 2.0)
    for projection_first, projection_second in zip(first, second):
        assert projection_first is not None
        assert projection_second is not None
        np.testing.assert_array_equal(projection_first, projection_second)


def test_project_comparison_returns_none_on_missing_values() -> None:
    projector = TSNEProjector.build(cat_features=[], cts_features=["cts_1", "cts_2"])
    dataset = pd.DataFrame({"cts_1": [1.0, None, 3.0], "cts_2": [3.0, 2.0, 1.0]})
    projections = projector.project_comparison(dataset_real=dataset, dataset_synthetic=dataset)
    assert projections == (None, None)
