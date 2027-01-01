import sys
from pathlib import Path

import pytest
from artifact_experiment._impl.backends.filesystem.native_run import FilesystemRun
from artifact_experiment._utils.ui import dir_open_button
from pytest_mock import MockerFixture


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(target=Path, name="home", value=lambda: tmp_path)
    return tmp_path


def test_init_valid(mocker: MockerFixture, home: Path) -> None:
    button = mocker.patch.object(target=dir_open_button, attribute="DirectoryOpenButton")
    run = FilesystemRun(experiment_id="experiment", run_id="run")
    assert run.experiment_id == "experiment"
    assert run.run_id == "run"
    assert run.is_active
    assert Path(run.experiment_dir) == home / "artifact_ml" / "experiment"
    assert Path(run.run_dir) == home / "artifact_ml" / "experiment" / "run"
    assert Path(run.run_dir).is_dir()
    button.assert_called_once_with(path=run.run_dir, description="Open Run Dir")


def test_init_valid_existing_run(mocker: MockerFixture, home: Path) -> None:
    mocker.patch.object(target=dir_open_button, attribute="DirectoryOpenButton")
    first_run = FilesystemRun(experiment_id="experiment", run_id="run")
    (Path(first_run.run_dir) / "result").touch()
    FilesystemRun(experiment_id="experiment", run_id="run")
    assert (Path(first_run.run_dir) / "result").is_file()


def test_init_valid_without_widgets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "artifact_experiment._utils.ui.dir_open_button", None)
    run = FilesystemRun(experiment_id="experiment", run_id="run")
    assert capsys.readouterr().out == f"Run directory created at: {run.run_dir}\n"


def test_stop_valid(mocker: MockerFixture) -> None:
    mocker.patch.object(target=dir_open_button, attribute="DirectoryOpenButton")
    run = FilesystemRun(experiment_id="experiment", run_id="run")
    run.stop()
    assert not run.is_active
