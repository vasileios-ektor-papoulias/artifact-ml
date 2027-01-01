import numpy as np
import pytest
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.pdf_calculator import (
    ScorePDFCalculator,
)
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from pytest_mock import MockerFixture

from tests._support.binary_classification.sample_data import BinaryDataTuple


@pytest.mark.parametrize(
    "split, expected_probs",
    [
        (BinarySampleSplit.ALL, [0.9, 0.4, 0.2, 0.6, 0.8, 0.1]),
        (BinarySampleSplit.POSITIVE, [0.9, 0.4, 0.8]),
        (BinarySampleSplit.NEGATIVE, [0.2, 0.6, 0.1]),
    ],
)
def test_compute(
    mocker: MockerFixture,
    binary_data_balanced: BinaryDataTuple,
    split: BinarySampleSplit,
    expected_probs: list[float],
) -> None:
    fake_array = np.array([[0.0, 0.0, 1.0, 1.0, 1.0]])
    patch_compute = mocker.patch.object(
        target=PDFCalculator, attribute="compute", return_value=fake_array
    )
    id_to_is_pos, _, id_to_prob_pos = binary_data_balanced
    result = ScorePDFCalculator.compute(
        id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, split=split
    )
    assert result is fake_array
    patch_compute.assert_called_once_with(seq_samples=mocker.ANY, n_bins=70)
    ls_samples = [list(sample) for sample in patch_compute.call_args.kwargs["seq_samples"]]
    assert ls_samples == [expected_probs]


def test_compute_multiple(binary_data_balanced: BinaryDataTuple) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_balanced
    splits = [BinarySampleSplit.NEGATIVE, BinarySampleSplit.ALL]
    result = ScorePDFCalculator.compute_multiple(
        id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, splits=splits
    )
    assert list(result) == splits
    for split, array in result.items():
        expected = ScorePDFCalculator.compute(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, split=split
        )
        np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize(
    "binary_data_dispatcher, expected_samples",
    [
        ("binary_data_balanced", [[0.9, 0.4, 0.8], [0.2, 0.6, 0.1]]),
        ("binary_data_all_positive", [[0.9, 0.8, 0.3], []]),
        ("binary_data_all_negative", [[], [0.1, 0.6, 0.2]]),
    ],
    indirect=["binary_data_dispatcher"],
)
def test_compute_overlaid(
    mocker: MockerFixture,
    binary_data_dispatcher: BinaryDataTuple,
    expected_samples: list[list[float]],
) -> None:
    fake_array = np.array([[0.0, 0.0, 1.0, 1.0, 1.0]])
    patch_compute = mocker.patch.object(
        target=PDFCalculator, attribute="compute", return_value=fake_array
    )
    id_to_is_pos, _, id_to_prob_pos = binary_data_dispatcher
    result = ScorePDFCalculator.compute_overlaid(
        id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos
    )
    assert result is fake_array
    patch_compute.assert_called_once_with(seq_samples=mocker.ANY, n_bins=70)
    ls_samples = [list(sample) for sample in patch_compute.call_args.kwargs["seq_samples"]]
    assert ls_samples == expected_samples


def test_compute_curve(binary_data_balanced: BinaryDataTuple) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_balanced
    result = ScorePDFCalculator.compute_curve(
        id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, split=BinarySampleSplit.POSITIVE
    )
    assert set(result[:, 0]) == {0}
    assert (result[0, 1], result[-1, 1]) == (0.4, 0.9)


def test_compute_overlaid_curves(binary_data_balanced: BinaryDataTuple) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_balanced
    result = ScorePDFCalculator.compute_overlaid_curves(
        id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos
    )
    series, points, _ = result.T
    assert (points[series == 0].min(), points[series == 0].max()) == (0.4, 0.9)
    assert (points[series == 1].min(), points[series == 1].max()) == (0.1, 0.6)
