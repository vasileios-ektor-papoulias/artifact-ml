from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import (
    DescriptiveStatistic,
    DescriptiveStatsCalculator,
)
from artifact_core._libs.tools.calculators.score_juxtaposition_calculator import (
    ScoreJuxtapositionCalculator,
)


class TableStatsCalculator:
    _n_datasets = 2

    @classmethod
    def compute_combined_alignment(
        cls,
        df_real: pd.DataFrame,
        df_synthetic: pd.DataFrame,
        cts_features: Sequence[str],
    ) -> Array:
        return ArrayStacker.stack(
            number_to_array={
                number: cls.compute_alignment(
                    df_real=df_real,
                    df_synthetic=df_synthetic,
                    cts_features=cts_features,
                    stat=stat,
                )
                for number, stat in enumerate(DescriptiveStatistic)
            },
            n_columns=cls._n_datasets,
        )

    @classmethod
    def compute_alignment(
        cls,
        df_real: pd.DataFrame,
        df_synthetic: pd.DataFrame,
        cts_features: Sequence[str],
        stat: DescriptiveStatistic,
    ) -> Array:
        feature_to_juxtaposition = cls.compute_juxtaposition(
            df_real=df_real, df_synthetic=df_synthetic, cts_features=cts_features, stat=stat
        )
        return np.array(list(feature_to_juxtaposition.values()), dtype=float).reshape(
            len(cts_features), cls._n_datasets
        )

    @classmethod
    def compute_juxtaposition(
        cls,
        df_real: pd.DataFrame,
        df_synthetic: pd.DataFrame,
        cts_features: Sequence[str],
        stat: DescriptiveStatistic,
    ) -> Mapping[str, np.ndarray]:
        dict_stats_real = cls._compute_stat_for_cts_features(
            df=df_real, cts_features=cts_features, stat=stat
        )
        dict_stats_synthetic = cls._compute_stat_for_cts_features(
            df=df_synthetic,
            cts_features=cts_features,
            stat=stat,
        )
        dict_juxtaposition_arrays = ScoreJuxtapositionCalculator.juxtapose_score_collections(
            scores_real=dict_stats_real,
            scores_synthetic=dict_stats_synthetic,
            keys=cts_features,
        )
        return dict_juxtaposition_arrays

    @classmethod
    def compute(
        cls,
        df: pd.DataFrame,
        cts_features: Sequence[str],
        stat: DescriptiveStatistic,
    ) -> dict[str, float]:
        dict_stats = cls._compute_stat_for_cts_features(df=df, cts_features=cts_features, stat=stat)
        return dict_stats

    @classmethod
    def _compute_stat_for_cts_features(
        cls,
        df: pd.DataFrame,
        cts_features: Sequence[str],
        stat: DescriptiveStatistic,
    ) -> dict[str, float]:
        cls._validate_no_missing_cols(set_cols=set(df.columns), set_cts_features=set(cts_features))
        dict_stats = {}
        for feature in cts_features:
            dict_stats[feature] = DescriptiveStatsCalculator.compute_stat(
                sr_cts_data=df[feature], stat=stat
            )
        return dict_stats

    @staticmethod
    def _validate_no_missing_cols(
        set_cols: set[str],
        set_cts_features: set[str],
    ):
        difference = set_cts_features.difference(set_cols)
        if difference:
            raise ValueError(f"Missing columns: {difference}.")
