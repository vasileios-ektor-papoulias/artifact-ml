import pytest
from artifact_experiment._utils.ui import dir_open_button
from artifact_experiment._utils.ui.dir_open_button import (
    DirectoryOpenButton,
    DirectoryOpenButtonConfig,
)
from pytest_mock import MockerFixture, MockType


@pytest.fixture
def display(mocker: MockerFixture) -> MockType:
    return mocker.patch.object(target=dir_open_button, attribute="display")


@pytest.mark.parametrize(
    "description, expected_description", [(None, "Open Dir"), ("Open Run Dir", "Open Run Dir")]
)
def test_button_valid(
    display: MockType, description: str | None, expected_description: str
) -> None:
    config = DirectoryOpenButtonConfig(open_button_icon="star", open_button_width="90px")
    button = DirectoryOpenButton(path="runs", description=description, config=config).button
    assert button.description == expected_description
    assert button.tooltip == "runs"
    assert button.icon == "star"
    assert button.layout.width == "90px"
    display.assert_called_once()
    shown_button, path_label = display.call_args.args[0].children
    assert shown_button is button
    assert path_label.description == "runs"
    assert path_label.disabled


@pytest.mark.parametrize("through_widget", [False, True])
def test_click_valid(mocker: MockerFixture, display: MockType, through_widget: bool) -> None:
    open_directory = mocker.patch.object(
        target=dir_open_button.DirectoryOpener, attribute="open_directory"
    )
    directory_open_button = DirectoryOpenButton(path="runs")
    open_directory.assert_not_called()
    clickable = directory_open_button.button if through_widget else directory_open_button
    clickable.click()
    open_directory.assert_called_once_with(path="runs")
