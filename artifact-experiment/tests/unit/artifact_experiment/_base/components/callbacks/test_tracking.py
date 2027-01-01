import pytest
from artifact_experiment._base.components.resources.tracking import TrackingCallbackResources
from artifact_experiment._base.primitives.data_split import DataSplit
from artifact_experiment._base.tracking.background.writer import ScoreWriter
from pytest_mock import MockerFixture

from tests._support.components.callbacks import ConstantTrackingCallback


@pytest.mark.parametrize(
    "trigger, data_split, expected_key",
    [
        (None, None, "LOSS"),
        ("EPOCH", None, "LOSS_EPOCH"),
        (None, DataSplit.TRAIN, "LOSS_TRAIN"),
        ("EPOCH", DataSplit.VALIDATION, "LOSS_EPOCH_VAL"),
        ("EPOCH", DataSplit.ALL, "LOSS_EPOCH"),
    ],
)
@pytest.mark.parametrize("value", [0.5, 0.0])
def test_execute_valid(
    mocker: MockerFixture,
    trigger: str | None,
    data_split: DataSplit | None,
    expected_key: str,
    value: float,
) -> None:
    writer = mocker.Mock(spec_set=ScoreWriter)
    callback = ConstantTrackingCallback(base_key="LOSS", value=value, writer=writer)
    assert callback.tracking_enabled
    writer.write.assert_not_called()
    callback.execute(resources=TrackingCallbackResources(trigger=trigger, data_split=data_split))
    assert callback.cache == {expected_key: value}
    writer.write.assert_called_once_with(name=expected_key, value=value)


def test_execute_valid_without_writer() -> None:
    callback = ConstantTrackingCallback(base_key="LOSS", value=0.5)
    assert not callback.tracking_enabled
    callback.execute(resources=TrackingCallbackResources())
    assert callback.value == 0.5
