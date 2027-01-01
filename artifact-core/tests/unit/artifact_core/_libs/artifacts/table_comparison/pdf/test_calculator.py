import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.artifacts.table_comparison.pdf.calculator import TabularPDFCalculator
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator


def test_compute_collection(df_small_real: pd.DataFrame, df_small_synthetic: pd.DataFrame) -> None:
    result = TabularPDFCalculator.compute_collection(
        seq_datasets=[df_small_real, df_small_synthetic],
        features_order=["cat_1", "cts_1", "cts_2"],
        cts_features=["cts_1"],
        cat_features=["cat_1"],
        cat_unique_map={"cat_1": ["A", "B", "C"]},
    )
    assert list(result) == ["cat_1", "cts_1"]
    np.testing.assert_allclose(
        result["cat_1"],
        np.array([[0, 0, 0.4], [0, 1, 0.4], [0, 2, 0.2], [1, 0, 0.2], [1, 1, 0.8], [1, 2, 0]]),
    )
    np.testing.assert_allclose(
        result["cts_1"],
        PDFCalculator.compute(
            seq_samples=[df_small_real["cts_1"], df_small_synthetic["cts_1"]], n_bins=50
        ),
    )


def test_compute_combined(df_small_real: pd.DataFrame, df_small_synthetic: pd.DataFrame) -> None:
    result = TabularPDFCalculator.compute_combined(
        seq_datasets=[df_small_real, df_small_synthetic],
        features_order=["cts_1", "cts_2", "cat_1"],
        cts_features=["cts_1"],
        cat_features=["cat_1"],
        cat_unique_map={"cat_1": ["A", "B", "C"]},
    )
    assert set(result[:, 0]) == {0, 2}
    np.testing.assert_allclose(
        result[result[:, 0] == 0, 1:],
        PDFCalculator.compute(
            seq_samples=[df_small_real["cts_1"], df_small_synthetic["cts_1"]], n_bins=50
        ),
    )
    np.testing.assert_allclose(
        result[result[:, 0] == 2, 1:],
        [
            [0, 0, 0, 0.4, np.nan],
            [0, 1, 1, 0.4, np.nan],
            [0, 2, 2, 0.2, np.nan],
            [1, 0, 0, 0.2, np.nan],
            [1, 1, 1, 0.8, np.nan],
            [1, 2, 2, 0, np.nan],
        ],
    )


@pytest.mark.parametrize("features_order, cts_features", [([], []), (["cts_1"], ["cts_1"])])
def test_compute_combined_without_rows(features_order: list[str], cts_features: list[str]) -> None:
    df = pd.DataFrame({"cts_1": pd.Series(dtype=float)})
    result = TabularPDFCalculator.compute_combined(
        seq_datasets=[df, df],
        features_order=features_order,
        cts_features=cts_features,
        cat_features=[],
        cat_unique_map={},
    )
    assert result.shape == (0, 6)
