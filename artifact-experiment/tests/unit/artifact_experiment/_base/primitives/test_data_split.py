import pytest
from artifact_experiment._base.primitives.data_split import DataSplit


@pytest.mark.parametrize(
    "data_split, name, expected",
    [
        (DataSplit.ALL, "LOSS", "LOSS"),
        (DataSplit.TRAIN, "LOSS", "LOSS_TRAIN"),
        (DataSplit.VALIDATION, "LOSS", "LOSS_VAL"),
        (DataSplit.TEST, "LOSS", "LOSS_TEST"),
        (DataSplit.TRAIN, "LOSS_TRAIN", "LOSS_TRAIN"),
        (DataSplit.TRAIN, "LOSSTRAIN", "LOSSTRAIN_TRAIN"),
        (DataSplit.TEST, "", "_TEST"),
    ],
)
def test_append_to_valid(data_split: DataSplit, name: str, expected: str) -> None:
    assert data_split.append_to(name=name) == expected


def test_suffix_valid() -> None:
    suffixes = [data_split.suffix for data_split in DataSplit]
    assert suffixes == ["", "TRAIN", "VAL", "TEST"]
