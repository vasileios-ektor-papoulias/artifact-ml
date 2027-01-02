import os

import pytest
from artifact_experiment._impl.backends.clear_ml.stores.scores import (
    ClearMLScore,
    ClearMLScoreSeries,
    ClearMLScoreStore,
)

RAW_SCORE = {"first": {"x": [0.0, 1.0], "y": [0.5, 0.25]}, "second": {"x": [0.0], "y": [1.0]}}


def test_score_series_valid() -> None:
    series = ClearMLScoreSeries(raw_series_data={"x": (0.0, 1.0), "y": (0.5, 0.25)})
    assert series.x == [0.0, 1.0]
    assert series.y == [0.5, 0.25]
    assert series.n_entries == len(series) == 2


@pytest.mark.parametrize("iterations, expected", [([], 0), ([0, 1], 2), ([0, 4], 5), ([2.0], 3)])
def test_score_series_next_iteration_valid(iterations: list[float], expected: int) -> None:
    series = ClearMLScoreSeries(raw_series_data={"x": iterations, "y": [0.5] * len(iterations)})
    assert series.next_iteration == expected


def test_score_valid() -> None:
    score = ClearMLScore.build(raw_score_data=RAW_SCORE)
    assert score.n_series == len(score) == 2
    assert score.get_series(series_name="first").y == [0.5, 0.25]
    assert score["second"].y == [1.0]
    assert list(score.dict_series) == ["first", "second"]


def test_score_raises() -> None:
    score = ClearMLScore.build(raw_score_data=RAW_SCORE)
    with pytest.raises(KeyError, match="series: third not found in score"):
        score.get_series(series_name="third")


@pytest.mark.parametrize(
    "root_dir, expected_n_entries", [("artifact_ml", 1), ("", 2), ("missing", 0)]
)
def test_build_valid(root_dir: str, expected_n_entries: int) -> None:
    path = os.path.join("artifact_ml", "LOSS")
    store = ClearMLScoreStore.build(
        raw_store_data={path: RAW_SCORE, "another": RAW_SCORE}, root_dir=root_dir
    )
    assert store.root_dir == root_dir
    assert store.n_entries == len(store) == expected_n_entries


@pytest.mark.parametrize("path", ["LOSS", os.path.join("artifact_ml", "LOSS")])
def test_get_valid(path: str) -> None:
    store = ClearMLScoreStore.build(
        raw_store_data={os.path.join("artifact_ml", "LOSS"): RAW_SCORE}, root_dir="artifact_ml"
    )
    assert store.get(path=path).n_series == 2
    assert store[path] is store.get(path=path)


def test_get_raises() -> None:
    store = ClearMLScoreStore.build(raw_store_data={}, root_dir="artifact_ml")
    with pytest.raises(KeyError, match="not found in store"):
        store.get(path="LOSS")
