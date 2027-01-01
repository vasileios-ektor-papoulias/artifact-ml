import numpy as np
import pytest
from artifact_torch._base.components.cache.score_cache import ScoreCache


@pytest.fixture
def score_cache() -> ScoreCache:
    score_cache = ScoreCache()
    score_cache.append(items={"train": 0.5})
    score_cache.append(items={"train": 0.25, "val": 0.75})
    score_cache.append(items={"val": 1.0})
    return score_cache


def test_append_valid(score_cache: ScoreCache) -> None:
    scores = score_cache.scores
    assert list(scores.columns) == ["train", "val"]
    np.testing.assert_array_equal(scores["train"].to_numpy(), [0.5, 0.25, np.nan])
    np.testing.assert_array_equal(scores["val"].to_numpy(), [np.nan, 0.75, 1.0])


def test_clear_valid(score_cache: ScoreCache) -> None:
    score_cache.clear()
    assert score_cache.scores.empty
    assert score_cache.is_empty


@pytest.mark.parametrize("key, expected", [("train", 0.25), ("val", 1.0), ("test", None)])
def test_get_latest_non_null_valid(
    score_cache: ScoreCache, key: str, expected: float | None
) -> None:
    assert score_cache.get_latest_non_null(key=key) == expected


def test_get_latest_non_null_valid_with_nan_only() -> None:
    score_cache = ScoreCache()
    score_cache.append(items={"train": float("nan")})
    assert score_cache.get_latest_non_null(key="train") is None


def test_append_valid_without_items() -> None:
    score_cache = ScoreCache()
    score_cache.append(items={})
    assert score_cache.scores.shape == (1, 0)
    score_cache.append(items={"train": 0.5})
    np.testing.assert_array_equal(score_cache.scores["train"].to_numpy(), [np.nan, 0.5])
