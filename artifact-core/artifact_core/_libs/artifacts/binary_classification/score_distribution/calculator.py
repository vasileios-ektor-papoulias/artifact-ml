from collections.abc import Hashable, Mapping, Sequence

import pandas as pd

from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.sampler import (
    ScoreDistributionSampler,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import (
    DescriptiveStatistic,
    DescriptiveStatsCalculator,
)


class ScoreStatsCalculator:
    @classmethod
    def compute_as_df(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        stats: Sequence[DescriptiveStatistic],
        splits: Sequence[BinarySampleSplit],
    ) -> pd.DataFrame:
        ls_split_stats: list[pd.Series] = [
            cls._compute_for_split(
                id_to_is_pos=id_to_is_pos,
                id_to_prob_pos=id_to_prob_pos,
                stats=stats,
                split=split,
            )
            for split in splits
        ]
        if not ls_split_stats:
            df = cls._format_result_empty(stats=stats)
        else:
            df = cls._format_result(ls_split_stats=ls_split_stats, splits=splits)
        return df

    @classmethod
    def compute_as_dict(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        stats: Sequence[DescriptiveStatistic],
        splits: Sequence[BinarySampleSplit],
    ) -> Mapping[DescriptiveStatistic, Mapping[BinarySampleSplit, float]]:
        if not stats or not splits:
            return {}
        df = cls.compute_as_df(
            id_to_is_pos=id_to_is_pos,
            id_to_prob_pos=id_to_prob_pos,
            stats=stats,
            splits=list(splits),
        )
        dict_result: dict[DescriptiveStatistic, dict[BinarySampleSplit, float]] = {}
        for stat in stats:
            dict_stat_by_split_name = df.T[stat.name].astype(float).to_dict()
            dict_stat_by_split = {split: dict_stat_by_split_name[split.name] for split in splits}
            dict_result[stat] = dict_stat_by_split
        return dict_result

    @classmethod
    def compute_by_split(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        stats: Sequence[DescriptiveStatistic],
        split: BinarySampleSplit,
    ) -> Mapping[DescriptiveStatistic, float]:
        if not stats:
            return {}
        df = cls.compute_as_df(
            id_to_is_pos=id_to_is_pos,
            id_to_prob_pos=id_to_prob_pos,
            stats=stats,
            splits=[split],
        )
        dict_stats_by_name = df[split.name].astype(float).to_dict()
        dict_stats = {stat: dict_stats_by_name[stat.name] for stat in stats}
        return dict_stats

    @classmethod
    def compute_by_stat(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        stat: DescriptiveStatistic,
        splits: Sequence[BinarySampleSplit],
    ) -> Mapping[BinarySampleSplit, float]:
        if not splits:
            return {}
        df = cls.compute_as_df(
            id_to_is_pos=id_to_is_pos,
            id_to_prob_pos=id_to_prob_pos,
            stats=[stat],
            splits=splits,
        )
        dict_stats_by_name = df.T[stat.name].astype(float).to_dict()
        dict_stats = {split: dict_stats_by_name[split.name] for split in splits}
        return dict_stats

    @classmethod
    def _compute_for_split(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        stats: Sequence[DescriptiveStatistic],
        split: BinarySampleSplit,
    ) -> pd.Series:
        samples = ScoreDistributionSampler.get_sample(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, split=split
        )
        sr_probs = pd.Series(samples, name=f"prob_pos[{split.name}]")
        sr_stats = DescriptiveStatsCalculator.compute_sr_stats(sr_cts_data=sr_probs, stats=stats)
        return sr_stats

    @staticmethod
    def _format_result(
        ls_split_stats: Sequence[pd.Series],
        splits: Sequence[BinarySampleSplit],
    ) -> pd.DataFrame:
        df = pd.concat(ls_split_stats, axis=1)
        df.columns = [split.name for split in splits]
        return df

    @staticmethod
    def _format_result_empty(
        stats: Sequence[DescriptiveStatistic],
    ) -> pd.DataFrame:
        idx = [stat.name for stat in stats]
        df = pd.DataFrame(index=idx)
        return df
