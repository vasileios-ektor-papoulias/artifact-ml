import os
from pathlib import Path

from pytest_mock import MockerFixture


def use_home(mocker: MockerFixture, home: Path) -> None:
    mocker.patch.dict(os.environ, {"HOME": str(home), "USERPROFILE": str(home)})
