from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from artifact_core._libs.tools.calculators.pmf_calculator import PMFCalculator


class TabularPDFCalculator:
    _n_bins = 50
    _n_columns = 5

    @classmethod
    def compute_combined(
        cls,
        seq_datasets: Sequence[pd.DataFrame],
        features_order: Sequence[str],
        cts_features: Sequence[str],
        cat_features: Sequence[str],
        cat_unique_map: Mapping[str, Sequence[str]],
    ) -> Array:
        feature_to_array = cls.compute_collection(
            seq_datasets=seq_datasets,
            features_order=features_order,
            cts_features=cts_features,
            cat_features=cat_features,
            cat_unique_map=cat_unique_map,
        )
        return ArrayStacker.stack(
            number_to_array={
                number: cls._convert_pmf_to_pdf(arr_pmf=feature_to_array[feature])
                if feature in cat_features
                else feature_to_array[feature]
                for number, feature in enumerate(features_order)
                if feature in feature_to_array
            },
            n_columns=cls._n_columns,
        )

    @classmethod
    def compute_collection(
        cls,
        seq_datasets: Sequence[pd.DataFrame],
        features_order: Sequence[str],
        cts_features: Sequence[str],
        cat_features: Sequence[str],
        cat_unique_map: Mapping[str, Sequence[str]],
    ) -> dict[str, Array]:
        feature_to_array: dict[str, Array] = {}
        for feature in features_order:
            if feature in cat_features:
                feature_to_array[feature] = PMFCalculator.compute(
                    seq_samples=[dataset[feature] for dataset in seq_datasets],
                    unique_categories=cat_unique_map.get(feature, []),
                )
            elif feature in cts_features:
                feature_to_array[feature] = PDFCalculator.compute(
                    seq_samples=[dataset[feature] for dataset in seq_datasets], n_bins=cls._n_bins
                )
        return feature_to_array

    @staticmethod
    def compute_curves(
        seq_datasets: Sequence[pd.DataFrame], cts_features: Sequence[str]
    ) -> dict[str, Array]:
        return {
            feature: PDFCalculator.compute_curves(
                seq_samples=[dataset[feature] for dataset in seq_datasets]
            )
            for feature in cts_features
        }

    @staticmethod
    def _convert_pmf_to_pdf(arr_pmf: Array) -> Array:
        series, categories, shares = arr_pmf.T
        no_smoothed_density = np.full(shape=len(arr_pmf), fill_value=np.nan)
        return np.column_stack([series, categories, categories, shares, no_smoothed_density])
