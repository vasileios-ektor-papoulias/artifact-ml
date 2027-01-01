import pytest
from artifact_torch._base.components.callbacks.checkpoint import CheckpointCallback
from artifact_torch._base.components.resources.checkpoint import CheckpointCallbackResources

from tests._support.file_writer import CheckpointRecorder


@pytest.mark.parametrize("period, expected_epochs", [(1, [1, 2, 3]), (2, [2]), (4, [])])
def test_execute_valid(period: int, expected_epochs: list[int]) -> None:
    writer = CheckpointRecorder()
    callback = CheckpointCallback(period=period, writer=writer)
    for epoch in range(1, 4):
        callback.execute(
            resources=CheckpointCallbackResources(export_data={"epoch": epoch}, epoch=epoch)
        )
    assert writer.checkpoints == {
        f"TRAINING_CHECKPOINTS/EPOCH_{epoch}.pth": {"epoch": epoch} for epoch in expected_epochs
    }
