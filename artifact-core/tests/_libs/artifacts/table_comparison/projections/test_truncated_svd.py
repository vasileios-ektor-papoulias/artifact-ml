import pandas as pd
import pytest
from artifact_core._libs.artifacts.table_comparison.projections.truncated_svd import (
    TruncatedSVDHyperparams,
    TruncatedSVDProjector,
)
from pytest_mock import MockerFixture
from sklearn.decomposition import TruncatedSVD


@pytest.mark.unit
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
):
    df, ls_cat_features, ls_cts_features = dataset_dispatcher
    projector = TruncatedSVDProjector.build(
        cat_features=ls_cat_features,
        cts_features=ls_cts_features,
        projector_config=projector_config,
    )
    mock_projection = "mock_projection"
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
    assert result_projection == mock_projection


@pytest.mark.unit
def test_project_returns_none_on_missing_values():
    projector = TruncatedSVDProjector.build(cat_features=[], cts_features=["cts_1", "cts_2"])
    dataset = pd.DataFrame({"cts_1": [1.0, None, 3.0], "cts_2": [3.0, 2.0, 1.0]})
    assert projector.project(dataset=dataset) is None
