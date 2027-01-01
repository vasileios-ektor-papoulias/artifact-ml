import os
from io import BytesIO

import numpy as np
import pytest
from artifact_experiment._impl.backends.mlflow.adapter import MlflowRunAdapter
from artifact_experiment._impl.backends.mlflow.loggers.array_collections import (
    MlflowArrayCollectionLogger,
)
from pytest_mock import MockerFixture

from tests._support.tracking.uploads import UploadRecorder


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=MlflowRunAdapter)
    run.get_ls_artifact_info.return_value = [mocker.sentinel.info] * n_logged
    run.log_file = UploadRecorder()
    MlflowArrayCollectionLogger(run=run).log(
        item_name="RESULT", item={"first": np.array([1.0]), "second": np.zeros(2)}
    )
    run.get_ls_artifact_info.assert_called_once_with(
        backend_path=os.path.join("artifacts", "array_collections", "RESULT")
    )
    assert len(run.log_file.records) == 1
    backend_dir, filename, content = run.log_file.records[0]
    assert backend_dir == "artifacts/array_collections/RESULT"
    assert filename == f"{expected_step}.npz"
    with np.load(BytesIO(content)) as arrays:
        assert sorted(arrays.files) == ["first", "second"]
        np.testing.assert_array_equal(arrays["first"], [1.0])
        np.testing.assert_array_equal(arrays["second"], [0.0, 0.0])
