from collections.abc import Sequence

import numpy as np
import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker


class CDFCalculator:
    _n_columns = 2

    @classmethod
    def compute(cls, seq_samples: Sequence[pd.Series]) -> Array:
        return ArrayStacker.stack(
            number_to_array={
                series: cls._compute_shares(sr_data=sr_data)
                for series, sr_data in enumerate(seq_samples)
            },
            n_columns=cls._n_columns,
        )

    @staticmethod
    def _compute_shares(sr_data: pd.Series) -> Array:
        values, counts = np.unique(ar=sr_data.dropna().to_numpy(dtype=float), return_counts=True)
        # Missing values have no place on the axis, but count as items.
        shares = np.cumsum(a=counts) / max(len(sr_data), 1)
        return np.column_stack([values, shares])
