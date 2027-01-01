from tests._support.trainers import LowestScoreTracker


def test_best_score_valid_before_first_update() -> None:
    assert LowestScoreTracker().best_score == float("inf")
