import sys

import pytest
from artifact_experiment._utils.system.env_detector import Environment, EnvironmentDetector
from IPython.core import getipython
from pytest_mock import MockerFixture


def _patch_process(mocker: MockerFixture, is_terminal: bool, shell: object | None) -> None:
    stdin = mocker.patch.object(target=sys, attribute="stdin")
    stdin.isatty.return_value = is_terminal
    mocker.patch.object(target=getipython, attribute="get_ipython", return_value=shell)


def _build_shell(name: str, module: str) -> object:
    return type(name, (), {"__module__": module})()


TERMINAL_SHELL = _build_shell(
    name="TerminalInteractiveShell", module="IPython.terminal.interactiveshell"
)
NOTEBOOK_SHELL = _build_shell(name="ZMQInteractiveShell", module="ipykernel.zmqshell")
OTHER_SHELL = _build_shell(name="ZMQInteractiveShell", module="another.package")


@pytest.mark.parametrize(
    "is_terminal, shell, expected",
    [
        (True, None, Environment.TERMINAL),
        (False, TERMINAL_SHELL, Environment.IPYTHON_TERMINAL),
        (False, NOTEBOOK_SHELL, Environment.JUPYTER_NOTEBOOK),
    ],
)
def test_detect_valid(
    mocker: MockerFixture, is_terminal: bool, shell: object | None, expected: Environment
) -> None:
    _patch_process(mocker=mocker, is_terminal=is_terminal, shell=shell)
    assert EnvironmentDetector.detect() is expected
    assert EnvironmentDetector.in_headed_environment()


@pytest.mark.parametrize("shell", [None, OTHER_SHELL])
def test_detect_raises(mocker: MockerFixture, shell: object | None) -> None:
    _patch_process(mocker=mocker, is_terminal=False, shell=shell)
    with pytest.raises(RuntimeError, match="Unable to detect a headed environment"):
        EnvironmentDetector.detect()
    assert not EnvironmentDetector.in_headed_environment()
