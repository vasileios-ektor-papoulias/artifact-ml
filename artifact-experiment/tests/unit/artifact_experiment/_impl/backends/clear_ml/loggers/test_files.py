import os

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.files import ClearMLFileLogger
from pytest_mock import MockerFixture


@pytest.mark.parametrize("n_logged", [0, 2])
def test_log_valid(mocker: MockerFixture, n_logged: int) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    run.get_exported_files.return_value.get_n_files.return_value = n_logged
    file = File(path_source="model.pt")
    ClearMLFileLogger(run=run).log(item_name="MODEL", item=file)
    path = os.path.join("files", "MODEL")
    run.get_exported_files.return_value.get_n_files.assert_called_once_with(path=path)
    run.log_file.assert_called_once_with(backend_dir=os.path.join(path, str(n_logged)), file=file)
