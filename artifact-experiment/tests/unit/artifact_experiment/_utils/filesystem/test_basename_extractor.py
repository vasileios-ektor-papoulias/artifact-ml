import os

import pytest
from artifact_experiment._utils.filesystem.basename_extractor import BasenameExtractor


@pytest.mark.parametrize(
    "path, expected",
    [
        (os.path.join("models", "best.pt"), "best"),
        ("model.tar.gz", "model.tar"),
        ("README", "README"),
        (".env", ".env"),
        (os.path.join("models", ""), ""),
    ],
)
def test_extract_valid(path: str, expected: str) -> None:
    assert BasenameExtractor.extract(path=path) == expected
