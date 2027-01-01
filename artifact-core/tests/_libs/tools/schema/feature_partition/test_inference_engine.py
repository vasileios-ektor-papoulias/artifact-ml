from typing import Any

import pandas as pd
import pytest
from artifact_core._libs.tools.schema.feature_partition.inference_engine import (
    FeaturePartitionInferenceEngine,
    FeaturePartitionStrategy,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "data, strategy, expected_cts, expected_cat",
    [
        (
            {"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]},
            FeaturePartitionStrategy.NATIVE_PANDAS,
            ["a", "b"],
            [],
        ),
        (
            {"a": ["x", "y", "z"], "b": ["p", "q", "r"]},
            FeaturePartitionStrategy.NATIVE_PANDAS,
            [],
            ["a", "b"],
        ),
        (
            {"num": [1, 2, 3], "cat": ["a", "b", "c"]},
            FeaturePartitionStrategy.NATIVE_PANDAS,
            ["num"],
            ["cat"],
        ),
        (
            {"x": [1.0, 2.0], "y": [True, False], "z": ["a", "b"]},
            FeaturePartitionStrategy.NATIVE_PANDAS,
            ["x", "y"],
            ["z"],
        ),
        ({}, FeaturePartitionStrategy.NATIVE_PANDAS, [], []),
        ({"a": [1, 2, 3]}, None, ["a"], []),
        ({"a": ["x", "y"]}, None, [], ["a"]),
    ],
)
def test_infer(
    data: dict[str, Any],
    strategy: FeaturePartitionStrategy | None,
    expected_cts: list[str],
    expected_cat: list[str],
):
    df = pd.DataFrame(data=data)
    if strategy is None:
        result = FeaturePartitionInferenceEngine.infer(df=df)
    else:
        result = FeaturePartitionInferenceEngine.infer(df=df, strategy=strategy)
    assert sorted(result.ls_cts_features) == sorted(expected_cts)
    assert sorted(result.ls_cat_features) == sorted(expected_cat)
    assert result.unknown_features == []


@pytest.mark.unit
def test_infer_raises_on_unknown_strategy():
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="Unsupported partition strategy"):
        FeaturePartitionInferenceEngine.infer(df=df, strategy="UNKNOWN")  # type: ignore
