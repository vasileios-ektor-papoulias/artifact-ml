from pathlib import Path

import pytest
from artifact_experiment._impl.backends.clear_ml.setup_validator import ClearMLSetupValidator

HOST = "CLEARML_API_HOST"
ACCESS_KEY = "CLEARML_API_ACCESS_KEY"
SECRET_KEY = "CLEARML_API_SECRET_KEY"


@pytest.mark.parametrize(
    "variables, has_config_file, expected",
    [
        ([], False, False),
        ([], True, True),
        ([HOST], False, True),
        ([HOST, ACCESS_KEY, SECRET_KEY], False, True),
        ([ACCESS_KEY, SECRET_KEY], False, False),
        ([ACCESS_KEY, SECRET_KEY], True, True),
    ],
)
def test_is_configured_valid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    variables: list[str],
    has_config_file: bool,
    expected: bool,
) -> None:
    config_path = tmp_path / "clearml.conf"
    if has_config_file:
        config_path.touch()
    monkeypatch.setattr(target=ClearMLSetupValidator, name="_config_path", value=config_path)
    for name in (HOST, ACCESS_KEY, SECRET_KEY):
        monkeypatch.setenv(name=name, value="value" if name in variables else "")
    assert ClearMLSetupValidator.is_configured() is expected


def test_get_setup_instructions_valid() -> None:
    instructions = ClearMLSetupValidator.get_setup_instructions()
    for expected in ("clearml-init", HOST, ACCESS_KEY, SECRET_KEY):
        assert expected in instructions
