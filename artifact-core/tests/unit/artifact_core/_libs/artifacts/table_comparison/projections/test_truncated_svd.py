import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.artifacts.table_comparison.projections.truncated_svd import (
    TruncatedSVDHyperparams,
    TruncatedSVDProjector,
)
from pytest_mock import MockerFixture
from sklearn.decomposition import TruncatedSVD


@pytest.mark.parametrize(
    "dataset_dispatcher, projector_config",
    [
        ("dataset_small", TruncatedSVDHyperparams(use_categorical=True)),
        ("dataset_small", TruncatedSVDHyperparams(use_categorical=False)),
        ("dataset_large", TruncatedSVDHyperparams(use_categorical=True)),
        ("dataset_large", TruncatedSVDHyperparams(use_categorical=False)),
        ("dataset_mixed", TruncatedSVDHyperparams(use_categorical=True)),
        ("dataset_mixed", TruncatedSVDHyperparams(use_categorical=False)),
    ],
    indirect=["dataset_dispatcher"],
)
def test_project(
    mocker: MockerFixture,
    dataset_dispatcher: tuple[pd.DataFrame, list[str], list[str]],
    projector_config: TruncatedSVDHyperparams,
) -> None:
    df, ls_cat_features, ls_cts_features = dataset_dispatcher
    projector = TruncatedSVDProjector.build(
        cat_features=ls_cat_features,
        cts_features=ls_cts_features,
        projector_config=projector_config,
    )
    mock_projection = np.array([[1.0, 2.0]])
    patcher_pca = mocker.patch.object(
        target=TruncatedSVD, attribute="fit_transform", return_value=mock_projection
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
    assert result_projection is mock_projection


def test_project_returns_none_on_missing_values() -> None:
    projector = TruncatedSVDProjector.build(cat_features=[], cts_features=["cts_1", "cts_2"])
    dataset = pd.DataFrame({"cts_1": [1.0, None, 3.0], "cts_2": [3.0, 2.0, 1.0]})
    assert projector.project(dataset=dataset) is None


def test_project_comparison_shows_a_shift() -> None:
    projector = TruncatedSVDProjector.build(cat_features=[], cts_features=["cts_1", "cts_2"])
    dataset_real = pd.DataFrame({"cts_1": [1.0, 2.0, 4.0, 3.0], "cts_2": [3.0, 2.0, 1.0, 5.0]})
    projection_real, projection_synthetic = projector.project_comparison(
        dataset_real=dataset_real, dataset_synthetic=dataset_real + 100.0
    )
    assert projection_real is not None
    assert projection_synthetic is not None
    shift = projection_synthetic - projection_real
    np.testing.assert_allclose(shift, np.broadcast_to(shift[0], shift.shape), atol=1e-8)
    assert np.linalg.norm(shift[0]) == pytest.approx(100.0 * np.sqrt(2.0))


def test_project_comparison_leaves_the_real_projection_unchanged() -> None:
    projector = TruncatedSVDProjector.build(cat_features=[], cts_features=["cts_1", "cts_2"])
    dataset_real = pd.DataFrame({"cts_1": [1.0, 2.0, 4.0, 3.0], "cts_2": [3.0, 2.0, 1.0, 5.0]})
    projection_real, _ = projector.project_comparison(
        dataset_real=dataset_real, dataset_synthetic=dataset_real * 7.0
    )
    projection_alone = projector.project(dataset=dataset_real)
    assert projection_real is not None
    assert projection_alone is not None
    np.testing.assert_allclose(projection_real, projection_alone)


def test_project_comparison_returns_none_on_missing_values() -> None:
    projector = TruncatedSVDProjector.build(cat_features=[], cts_features=["cts_1", "cts_2"])
    dataset = pd.DataFrame({"cts_1": [1.0, None, 3.0], "cts_2": [3.0, 2.0, 1.0]})
    projections = projector.project_comparison(dataset_real=dataset, dataset_synthetic=dataset)
    assert projections == (None, None)


def test_project_returns_none_on_one_row() -> None:
    projector = TruncatedSVDProjector.build(cat_features=[], cts_features=["cts_1", "cts_2"])
    dataset_one_row = pd.DataFrame({"cts_1": [1.0], "cts_2": [3.0]})
    dataset = pd.DataFrame({"cts_1": [1.0, 2.0, 4.0], "cts_2": [3.0, 2.0, 1.0]})
    assert projector.project(dataset=dataset_one_row) is None
    projections = projector.project_comparison(
        dataset_real=dataset_one_row, dataset_synthetic=dataset
    )
    assert projections == (None, None)
