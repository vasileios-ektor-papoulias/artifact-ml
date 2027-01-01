import os

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.loggers.files import NeptuneFileLogger
from pytest_mock import MockerFixture


@pytest.mark.parametrize("n_logged, expected_step", [(0, "1"), (2, "3")])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: str) -> None:
    run = mocker.Mock(spec_set=NeptuneRunAdapter)
    run.get_namespace_data.return_value = {str(step): "file" for step in range(n_logged)}
    file = File(path_source=os.path.join("models", "best.pt"))
    NeptuneFileLogger(run=run).log(item_name="MODEL", item=file)
    path = os.path.join("files", "MODEL")
    run.get_namespace_data.assert_called_once_with(backend_path=path)
    run.log_file.assert_called_once_with(
        backend_dir=f"{os.path.join(path, expected_step)}/best", file=file
    )
