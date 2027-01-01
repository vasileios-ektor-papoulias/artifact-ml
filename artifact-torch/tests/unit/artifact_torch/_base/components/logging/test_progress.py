import pytest
from artifact_torch._base.components.logging.progress import (
    TrackingScoreInfo,
    TrainingProgressLogger,
)


def build_score_info(latest_score: float) -> TrackingScoreInfo:
    return TrackingScoreInfo(
        score_key="ACCURACY", latest_score=latest_score, best_score=0.9, best_epoch=2
    )


@pytest.mark.parametrize(
    "train_loss, val_loss, score_info, expected",
    [
        (None, None, None, "(Epoch 3)"),
        (0.5, None, None, "(Epoch 3)---> Train Loss: 0.5000"),
        (0.5, 0.25, None, "(Epoch 3)---> Train Loss: 0.5000 | Val Loss: 0.2500"),
        (0.0, 0.0, None, "(Epoch 3)---> Train Loss: 0.0000 | Val Loss: 0.0000"),
        (
            None,
            None,
            build_score_info(latest_score=0.8),
            "(Epoch 3) |ACCURACY: 0.8000 | Best ACCURACY: 0.9000 @ (Epoch 2)",
        ),
        (None, None, build_score_info(latest_score=float("nan")), "(Epoch 3)"),
    ],
)
def test_get_progress_update_valid(
    train_loss: float | None,
    val_loss: float | None,
    score_info: TrackingScoreInfo | None,
    expected: str,
) -> None:
    desc = TrainingProgressLogger.get_progress_update(
        n_epochs_elapsed=3,
        train_loss=train_loss,
        val_loss=val_loss,
        tracking_score_info=score_info,
    )
    assert desc == expected
