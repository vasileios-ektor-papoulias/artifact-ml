import pytest
from artifact_core._libs.tools.plotters.text_wrapper import TextWrapper


@pytest.mark.parametrize("text", ["", "MaxHR", "two  spaces"])
def test_wrap_leaves_short_text(text: str) -> None:
    assert TextWrapper.wrap(text=text) == text


@pytest.mark.parametrize("text", ["a name of many words " * 5, "x" * 100])
def test_wrap(text: str) -> None:
    lines = TextWrapper.wrap(text=text).split("\n")
    assert len(lines) > 1
    assert all(len(line) <= 45 for line in lines)
    assert "".join(lines).replace(" ", "") == text.replace(" ", "")
