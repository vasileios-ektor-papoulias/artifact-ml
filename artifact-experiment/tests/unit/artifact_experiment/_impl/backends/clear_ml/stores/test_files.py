import os

import pytest
from artifact_experiment._impl.backends.clear_ml.stores.files import ClearMLFileStore
from clearml.binding.artifacts import Artifact
from pytest_mock import MockerFixture

FIRST_PATH = os.path.join("artifact_ml", "MODEL", "0")
SECOND_PATH = os.path.join("artifact_ml", "MODEL", "1")
OTHER_PATH = os.path.join("artifact_ml", "MODEL_BEST", "0")
PATHS = [FIRST_PATH, SECOND_PATH, OTHER_PATH, "another"]


@pytest.fixture
def files(mocker: MockerFixture) -> dict[str, Artifact]:
    return {path: mocker.Mock(spec=Artifact) for path in PATHS}


@pytest.mark.parametrize(
    "root_dir, expected_paths", [("artifact_ml", PATHS[:3]), ("", PATHS), (None, PATHS)]
)
def test_build_valid(
    files: dict[str, Artifact], root_dir: str | None, expected_paths: list[str]
) -> None:
    store = ClearMLFileStore.build(dict_all_files=files, root_dir=root_dir)
    assert list(store.dict_all_files) == expected_paths
    assert store.n_entries == len(store) == len(expected_paths)


def test_get_valid(files: dict[str, Artifact]) -> None:
    store = ClearMLFileStore.build(dict_all_files=files, root_dir="artifact_ml")
    assert store.get(path=os.path.join("MODEL", "1")) is files[SECOND_PATH]


def test_get_raises(files: dict[str, Artifact]) -> None:
    store = ClearMLFileStore.build(dict_all_files=files, root_dir="artifact_ml")
    with pytest.raises(KeyError, match="doesn't exist"):
        store.get(path="MODEL")


@pytest.mark.parametrize(
    "path, expected_paths",
    [("MODEL", [FIRST_PATH, SECOND_PATH]), ("MODEL_BEST", [OTHER_PATH]), ("WEIGHTS", [])],
)
def test_get_history_valid(
    files: dict[str, Artifact], path: str, expected_paths: list[str]
) -> None:
    store = ClearMLFileStore.build(dict_all_files=files, root_dir="artifact_ml")
    assert list(store.get_history(path=path)) == expected_paths
    assert store.get_n_files(path=path) == len(expected_paths)
