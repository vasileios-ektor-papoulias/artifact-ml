from collections.abc import Callable
from pathlib import Path

import pytest
from artifact_core._bootstrap.config.override_locator import ConfigOverrideLocator
from pytest_mock import MockerFixture, MockType


@pytest.fixture
def mock_directory_locator(
    mocker: MockerFixture,
) -> Callable[[Path | None], MockType]:
    def _mock_find(return_value: Path | None) -> MockType:
        patch_path = "artifact_core._utils.filesystem.directory_locator.DirectoryLocator.find"
        return mocker.patch(patch_path, return_value=return_value)

    return _mock_find


@pytest.mark.parametrize(
    "mock_return_value",
    [Path("/home/user/project/.artifact-ml"), Path("/tmp/.artifact-ml"), None],
)
def test_find(
    mock_directory_locator: Callable[[Path | None], MockType],
    mock_return_value: Path | None,
) -> None:
    mock_find = mock_directory_locator(mock_return_value)
    result = ConfigOverrideLocator.find()
    mock_find.assert_called_once_with(marker=".artifact-ml")
    assert result == mock_return_value
