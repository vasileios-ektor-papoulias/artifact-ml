import subprocess
import sys
from pathlib import Path

import pytest
from artifact_experiment._utils.system.dir_opener import DirectoryOpener
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "platform, expected_command",
    [
        ("win32", 'start "" "runs"'),
        ("darwin", ["open", "runs"]),
        ("linux", ["xdg-open", "runs"]),
    ],
)
def test_open_directory_valid(
    mocker: MockerFixture, platform: str, expected_command: str | list[str]
) -> None:
    mocker.patch.object(target=sys, attribute="platform", new=platform)
    popen = mocker.patch.object(target=subprocess, attribute="Popen")
    DirectoryOpener.open_directory(path="runs")
    popen.assert_called_once()
    assert popen.call_args.args == (expected_command,)


@pytest.mark.parametrize("platform", ["win32", "darwin", "linux", "sunos5"])
@pytest.mark.parametrize(
    "exists, expected_message",
    [(True, "Directory is available at: "), (False, "Directory does not exist: ")],
)
def test_open_directory_valid_without_opener(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    platform: str,
    exists: bool,
    expected_message: str,
) -> None:
    mocker.patch.object(target=sys, attribute="platform", new=platform)
    mocker.patch.object(target=subprocess, attribute="Popen", side_effect=OSError)
    path = str(tmp_path if exists else tmp_path / "missing")
    DirectoryOpener.open_directory(path=path)
    assert capsys.readouterr().out == f"{expected_message}{path}\n"
