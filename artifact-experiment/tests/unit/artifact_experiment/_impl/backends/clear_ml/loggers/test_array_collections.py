import os
from io import BytesIO

import numpy as np
import pytest
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.array_collections import (
    ClearMLArrayCollectionLogger,
)
from pytest_mock import MockerFixture

from tests._support.tracking.uploads import UploadRecorder


@pytest.mark.parametrize("n_logged", [0, 2])
def test_log_valid(mocker: MockerFixture, n_logged: int) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    run.get_exported_files.return_value.get_n_files.return_value = n_logged
    run.log_file = UploadRecorder()
    ClearMLArrayCollectionLogger(run=run).log(
        item_name="RESULT", item={"first": np.array([1.0]), "second": np.zeros(2)}
    )
    run.get_exported_files.return_value.get_n_files.assert_called_once_with(
        path=os.path.join("artifacts", "array_collections", "RESULT")
    )
    assert len(run.log_file.records) == 1
    backend_dir, filename, content = run.log_file.records[0]
    assert backend_dir == f"artifacts/array_collections/RESULT/{n_logged}"
    assert filename == f"{n_logged}.npz"
    with np.load(BytesIO(content)) as arrays:
        assert sorted(arrays.files) == ["first", "second"]
        np.testing.assert_array_equal(arrays["first"], [1.0])
        np.testing.assert_array_equal(arrays["second"], [0.0, 0.0])
