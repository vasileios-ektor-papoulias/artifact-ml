import os
from io import BytesIO

import numpy as np
import pytest
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.arrays import ClearMLArrayLogger
from pytest_mock import MockerFixture

from tests._support.tracking.uploads import UploadRecorder


@pytest.mark.parametrize("n_logged", [0, 2])
def test_log_valid(mocker: MockerFixture, n_logged: int) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    run.get_exported_files.return_value.get_n_files.return_value = n_logged
    run.log_file = UploadRecorder()
    ClearMLArrayLogger(run=run).log(item_name="RESULT", item=np.array([1.0, 2.0]))
    run.get_exported_files.return_value.get_n_files.assert_called_once_with(
        path=os.path.join("artifacts", "arrays", "RESULT")
    )
    assert len(run.log_file.records) == 1
    backend_dir, filename, content = run.log_file.records[0]
    assert backend_dir == f"artifacts/arrays/RESULT/{n_logged}"
    assert filename == f"{n_logged}.npy"
    np.testing.assert_array_equal(np.load(BytesIO(content)), [1.0, 2.0])
