import os
from pathlib import Path

import pytest
from artifact_experiment._utils.filesystem.incremental_paths import (
    IncrementalPathFormatter,
    IncrementalPathGenerator,
)


@pytest.mark.parametrize(
    "extension, expected_filename", [(None, "3"), ("npy", "3.npy"), (".npy", "3.npy")]
)
def test_format_valid(extension: str | None, expected_filename: str) -> None:
    path = IncrementalPathFormatter.format(dir_path="arrays", next_idx=3, extension=extension)
    assert path == os.path.join("arrays", expected_filename)


@pytest.mark.parametrize(
    "filenames, ext, expected_filename",
    [
        ([], "npy", "0.npy"),
        (["0.npy", "1.npy"], "npy", "2.npy"),
        (["0.npy", "1.npy"], ".npy", "2.npy"),
        (["0.npy", "7.npy"], "npy", "8.npy"),
        (["9.npy", "10.npy"], "npy", "11.npy"),
        (["5.png", "notes.npy", "-3.npy"], "npy", "0.npy"),
        ([], None, "0"),
        (["0", "1", "5.npy"], None, "2"),
    ],
)
def test_generate_valid(
    tmp_path: Path, filenames: list[str], ext: str | None, expected_filename: str
) -> None:
    for filename in filenames:
        (tmp_path / filename).touch()
    path = IncrementalPathGenerator.generate(dir_path=str(tmp_path), ext=ext)
    assert path == os.path.join(str(tmp_path), expected_filename)


def test_generate_valid_missing_directory(tmp_path: Path) -> None:
    dir_path = tmp_path / "artifacts" / "arrays"
    path = IncrementalPathGenerator.generate(dir_path=str(dir_path), ext="npy")
    assert dir_path.is_dir()
    assert path == os.path.join(str(dir_path), "0.npy")
