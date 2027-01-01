from pathlib import Path

import pytest
from artifact_torch._utils.filesystem.filename_appender import FilenameModifier


@pytest.mark.parametrize("filepath", ["folder/model.pth", Path("folder/model.pth")])
def test_append_valid(filepath: str | Path) -> None:
    assert FilenameModifier.append(filepath=filepath, text="_best") == Path("folder/model_best.pth")


@pytest.mark.parametrize("filepath", ["folder/model.pth", Path("folder/model.pth")])
def test_replace_valid(filepath: str | Path) -> None:
    assert FilenameModifier.replace(filepath=filepath, new_basename="best") == Path(
        "folder/best.pth"
    )
