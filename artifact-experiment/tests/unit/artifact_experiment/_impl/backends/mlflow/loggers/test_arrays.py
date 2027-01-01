import os
from io import BytesIO

import numpy as np
import pytest
from artifact_experiment._impl.backends.mlflow.adapter import MlflowRunAdapter
from artifact_experiment._impl.backends.mlflow.loggers.arrays import MlflowArrayLogger
from pytest_mock import MockerFixture

from tests._support.tracking.uploads import UploadRecorder


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=MlflowRunAdapter)
    run.get_ls_artifact_info.return_value = [mocker.sentinel.info] * n_logged
    run.log_file = UploadRecorder()
    MlflowArrayLogger(run=run).log(item_name="RESULT", item=np.array([1.0, 2.0]))
    run.get_ls_artifact_info.assert_called_once_with(
        backend_path=os.path.join("artifacts", "arrays", "RESULT")
    )
    assert len(run.log_file.records) == 1
    backend_dir, filename, content = run.log_file.records[0]
    assert backend_dir == "artifacts/arrays/RESULT"
    assert filename == f"{expected_step}.npy"
    np.testing.assert_array_equal(np.load(BytesIO(content)), [1.0, 2.0])
