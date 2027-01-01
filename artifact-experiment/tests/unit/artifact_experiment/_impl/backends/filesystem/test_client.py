from pathlib import Path

import pytest
from artifact_experiment._impl.backends.filesystem.client import FilesystemTrackingClient
from artifact_experiment._impl.backends.filesystem.native_run import FilesystemRun
from artifact_experiment._utils.ui import dir_open_button
from pytest_mock import MockerFixture


@pytest.mark.parametrize("from_native_run", [False, True])
def test_build_valid(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, from_native_run: bool
) -> None:
    monkeypatch.setattr(target=Path, name="home", value=lambda: tmp_path)
    mocker.patch.object(target=dir_open_button, attribute="DirectoryOpenButton")
    if from_native_run:
        client = FilesystemTrackingClient.from_native_run(
            native_run=FilesystemRun(experiment_id="experiment", run_id="run")
        )
    else:
        client = FilesystemTrackingClient.build(experiment_id="experiment", run_id="run")
    assert Path(client.experiment_dir) == tmp_path / "artifact_ml" / "experiment"
    assert Path(client.run_dir) == tmp_path / "artifact_ml" / "experiment" / "run"
    client.log_score(score=0.5, name="LOSS")
    client.stop()
    assert not client.run.is_active
    scores_path = Path(client.run_dir) / "artifacts" / "scores" / "LOSS"
    assert scores_path.read_text() == "value\n0.5\n"
