from collections.abc import Sequence

import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker
from artifact_core._libs.tools.calculators.cdf_calculator import CDFCalculator


class TabularCDFCalculator:
    _n_columns = 3

    @classmethod
    def compute_combined(
        cls,
        seq_datasets: Sequence[pd.DataFrame],
        features_order: Sequence[str],
        cts_features: Sequence[str],
    ) -> Array:
        feature_to_array = cls.compute_collection(
            seq_datasets=seq_datasets, cts_features=cts_features
        )
        return ArrayStacker.stack(
            number_to_array={
                number: feature_to_array[feature]
                for number, feature in enumerate(features_order)
                if feature in feature_to_array
            },
            n_columns=cls._n_columns,
        )

    @classmethod
    def compute_collection(
        cls, seq_datasets: Sequence[pd.DataFrame], cts_features: Sequence[str]
    ) -> dict[str, Array]:
        return {
            feature: CDFCalculator.compute(
                seq_samples=[dataset[feature] for dataset in seq_datasets]
            )
            for feature in cts_features
        }
