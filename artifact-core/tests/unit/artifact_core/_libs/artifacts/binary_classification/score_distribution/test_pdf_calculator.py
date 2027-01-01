import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.pdf_calculator import (
    ScorePDFCalculator,
)
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator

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
    binary_data_balanced: BinaryDataTuple, split: BinarySampleSplit, expected_probs: list[float]
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_balanced
    result = ScorePDFCalculator.compute(
        id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, split=split
    )
    expected = PDFCalculator.compute(ls_samples=[pd.Series(expected_probs)], n_bins=70)
    np.testing.assert_allclose(result, expected)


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
    binary_data_dispatcher: BinaryDataTuple, expected_samples: list[list[float]]
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_dispatcher
    result = ScorePDFCalculator.compute_overlaid(
        id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos
    )
    expected = PDFCalculator.compute(
        ls_samples=[pd.Series(sample, dtype=float) for sample in expected_samples], n_bins=70
    )
    np.testing.assert_allclose(result, expected)
