from pathlib import Path

import pytest
from artifact_experiment._impl.backends.clear_ml.setup_validator import ClearMLSetupValidator

HOST = "CLEARML_API_HOST"
ACCESS_KEY = "CLEARML_API_ACCESS_KEY"
SECRET_KEY = "CLEARML_API_SECRET_KEY"
CONFIG_FILE = "CLEARML_CONFIG_FILE"


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(
        target=ClearMLSetupValidator, name="_config_path", value=tmp_path / "clearml.conf"
    )
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name=name, value=str(tmp_path))
    for name in (HOST, ACCESS_KEY, SECRET_KEY, CONFIG_FILE):
        monkeypatch.delenv(name=name, raising=False)
    return tmp_path


@pytest.mark.parametrize(
    "variables, has_config_file, expected",
    [
        ([], False, False),
        ([], True, True),
        ([HOST], False, False),
        ([HOST], True, True),
        ([HOST, ACCESS_KEY], False, False),
        ([HOST, SECRET_KEY], False, False),
        ([HOST, ACCESS_KEY, SECRET_KEY], False, True),
        ([ACCESS_KEY, SECRET_KEY], False, False),
        ([ACCESS_KEY, SECRET_KEY], True, True),
    ],
)
def test_is_configured_valid(
    monkeypatch: pytest.MonkeyPatch,
    home: Path,
    variables: list[str],
    has_config_file: bool,
    expected: bool,
) -> None:
    if has_config_file:
        (home / "clearml.conf").touch()
    for name in (HOST, ACCESS_KEY, SECRET_KEY):
        monkeypatch.setenv(name=name, value="value" if name in variables else " ")
    assert ClearMLSetupValidator.is_configured() is expected


@pytest.mark.parametrize(
    "config_file, existing_files, expected",
    [
        ("~/team.conf", ["team.conf"], True),
        (" ~/team.conf ", ["team.conf"], True),
        ("~/team.conf", [], False),
        ("~/team.conf", ["clearml.conf"], False),
        ("~", ["clearml.conf"], False),
        (" ", ["clearml.conf"], True),
    ],
)
def test_is_configured_valid_config_file_variable(
    monkeypatch: pytest.MonkeyPatch,
    home: Path,
    config_file: str,
    existing_files: list[str],
    expected: bool,
) -> None:
    for filename in existing_files:
        (home / filename).touch()
    monkeypatch.setenv(name=CONFIG_FILE, value=config_file)
    assert ClearMLSetupValidator.is_configured() is expected


def test_get_setup_instructions_valid() -> None:
    instructions = ClearMLSetupValidator.get_setup_instructions()
    for expected in ("clearml-init", HOST, ACCESS_KEY, SECRET_KEY, CONFIG_FILE):
        assert expected in instructions
