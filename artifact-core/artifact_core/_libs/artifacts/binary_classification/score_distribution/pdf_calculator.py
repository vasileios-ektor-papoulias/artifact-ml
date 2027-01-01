from collections.abc import Hashable, Mapping, Sequence

import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.sampler import (
    ScoreDistributionSampler,
)
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator


class ScorePDFCalculator:
    _n_bins = 70
    _overlaid_splits = (BinarySampleSplit.POSITIVE, BinarySampleSplit.NEGATIVE)

    @classmethod
    def compute_multiple(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        splits: Sequence[BinarySampleSplit],
    ) -> dict[BinarySampleSplit, Array]:
        return {
            split: cls.compute(
                id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, split=split
            )
            for split in splits
        }

    @classmethod
    def compute(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        split: BinarySampleSplit,
    ) -> Array:
        ls_samples = cls._get_samples(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, splits=[split]
        )
        return PDFCalculator.compute(seq_samples=ls_samples, n_bins=cls._n_bins)

    @classmethod
    def compute_overlaid(
        cls, id_to_is_pos: Mapping[Hashable, bool], id_to_prob_pos: Mapping[Hashable, float]
    ) -> Array:
        ls_samples = cls._get_samples(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, splits=cls._overlaid_splits
        )
        return PDFCalculator.compute(seq_samples=ls_samples, n_bins=cls._n_bins)

    @classmethod
    def compute_curve(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        split: BinarySampleSplit,
    ) -> Array:
        ls_samples = cls._get_samples(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, splits=[split]
        )
        return PDFCalculator.compute_curves(seq_samples=ls_samples)

    @classmethod
    def compute_overlaid_curves(
        cls, id_to_is_pos: Mapping[Hashable, bool], id_to_prob_pos: Mapping[Hashable, float]
    ) -> Array:
        ls_samples = cls._get_samples(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, splits=cls._overlaid_splits
        )
        return PDFCalculator.compute_curves(seq_samples=ls_samples)

    @staticmethod
    def _get_samples(
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        splits: Sequence[BinarySampleSplit],
    ) -> list[pd.Series]:
        split_to_sample = ScoreDistributionSampler.get_dict_samples(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, splits=splits
        )
        return [pd.Series(data=split_to_sample[split], dtype=float) for split in splits]
