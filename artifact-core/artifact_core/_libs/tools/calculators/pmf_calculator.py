from collections.abc import Sequence

import numpy as np
import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker


class PMFCalculator:
    _n_columns = 2

    @classmethod
    def compute(cls, seq_samples: Sequence[pd.Series], unique_categories: Sequence[str]) -> Array:
        return ArrayStacker.stack(
            number_to_array={
                series: cls._compute_shares(sr_data=sr_data, unique_categories=unique_categories)
                for series, sr_data in enumerate(seq_samples)
            },
            n_columns=cls._n_columns,
        )

    @staticmethod
    def _compute_shares(sr_data: pd.Series, unique_categories: Sequence[str]) -> Array:
        sr_shares = sr_data.value_counts(normalize=True).reindex(
            index=list(unique_categories), fill_value=0
        )
        return np.column_stack(
            [np.arange(len(unique_categories), dtype=float), sr_shares.to_numpy(dtype=float)]
        )
