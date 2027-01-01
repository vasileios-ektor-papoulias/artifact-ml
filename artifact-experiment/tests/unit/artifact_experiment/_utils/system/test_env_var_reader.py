import os

import pytest
from artifact_experiment._utils.system import env_var_reader
from artifact_experiment._utils.system.env_var_reader import EnvVarReader
from pytest_mock import MockerFixture

NAME = "ARTIFACT_ML_TEST_VARIABLE"


@pytest.fixture(autouse=True)
def without_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name=NAME, value="")
    monkeypatch.delenv(name=NAME)


def test_get_valid_from_environment(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    getpass = mocker.patch.object(target=env_var_reader, attribute="getpass")
    monkeypatch.setenv(name=NAME, value="from environment")
    assert EnvVarReader.get(env_var_name=NAME) == "from environment"
    getpass.assert_not_called()


@pytest.mark.parametrize(
    "prompt, set_env, expected_prompt, expected_variable",
    [
        (None, False, f"{NAME}: ", None),
        ("Token? ", False, "Token? ", None),
        (None, True, f"{NAME}: ", "typed"),
    ],
)
def test_get_valid_from_prompt(
    mocker: MockerFixture,
    prompt: str | None,
    set_env: bool,
    expected_prompt: str,
    expected_variable: str | None,
) -> None:
    mocker.patch.object(
        target=env_var_reader.EnvironmentDetector,
        attribute="in_headed_environment",
        return_value=True,
    )
    getpass = mocker.patch.object(target=env_var_reader, attribute="getpass", return_value="typed")
    assert EnvVarReader.get(env_var_name=NAME, prompt=prompt, set_env=set_env) == "typed"
    getpass.assert_called_once_with(prompt=expected_prompt)
    assert os.environ.get(NAME) == expected_variable


def test_get_raises(mocker: MockerFixture) -> None:
    mocker.patch.object(
        target=env_var_reader.EnvironmentDetector,
        attribute="in_headed_environment",
        return_value=False,
    )
    with pytest.raises(RuntimeError, match=f"{NAME} must be set as an environment variable"):
        EnvVarReader.get(env_var_name=NAME)
