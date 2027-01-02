from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from artifact_experiment._utils.filesystem.npz_writer import NpzWriter
from numpy.typing import NDArray


@pytest.mark.parametrize(
    "names",
    [
        [],
        ["first", "second"],
        ["file", "allow_pickle", "args", "kwds"],
        ["group/first", "group/second", "n/a"],
        ["arr_0", "two words", "Ä: $", "weights.v1", ""],
    ],
)
def test_write_valid_names(tmp_path: Path, names: list[str]) -> None:
    path = tmp_path / "0.npz"
    NpzWriter.write(
        path=str(path), arrays={name: np.array([index]) for index, name in enumerate(names)}
    )
    with np.load(file=path) as arrays:
        assert arrays.files == names
        assert [arrays[name].tolist() for name in names] == [[index] for index in range(len(names))]


@pytest.mark.parametrize(
    "array",
    [
        np.array(0.5),
        np.zeros(shape=(0, 3)),
        np.arange(6, dtype=np.int16).reshape(2, 3),
        np.asfortranarray(np.arange(6.0).reshape(2, 3)),
        np.array(["a", "Ä"]),
        np.array([{"a": 1}, None, "text"], dtype=object),
    ],
)
def test_write_valid_same_as_numpy(tmp_path: Path, array: NDArray[np.generic]) -> None:
    NpzWriter.write(path=str(tmp_path / "written.npz"), arrays={"array": array})
    np.savez_compressed(file=tmp_path / "expected.npz", array=array)
    with (
        np.load(file=tmp_path / "written.npz", allow_pickle=True) as written,
        np.load(file=tmp_path / "expected.npz", allow_pickle=True) as expected,
    ):
        assert written["array"].dtype == expected["array"].dtype
        assert written["array"].shape == expected["array"].shape
        np.testing.assert_array_equal(written["array"], expected["array"])


def test_write_valid_compresses(tmp_path: Path) -> None:
    path = tmp_path / "0.npz"
    NpzWriter.write(path=str(path), arrays={"zeros": np.zeros(1000)})
    with ZipFile(file=path) as archive:
        assert [info.compress_type for info in archive.infolist()] == [ZIP_DEFLATED]
    assert path.stat().st_size < 1000
