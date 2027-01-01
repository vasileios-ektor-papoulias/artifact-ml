import numpy as np
import pandas as pd
import pytest
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS, NoArtifactHyperparams
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._libs.artifacts.table_comparison.descriptive_stats.calculator import (
    TableStatsCalculator,
)
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.table_comparison._artifacts.arrays.descriptive_stats import (
    DescriptiveStatsAlignmentArray,
    FirstQuartileAlignmentArray,
    MaxAlignmentArray,
    MeanAlignmentArray,
    MedianAlignmentArray,
    MinAlignmentArray,
    STDAlignmentArray,
    ThirdQuartileAlignmentArray,
    VarianceAlignmentArray,
)
from artifact_core.table_comparison._artifacts.base import TableComparisonArray
from pytest_mock import MockerFixture


def test_compute_combined(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    patch_compute = mocker.patch.object(
        target=TableStatsCalculator,
        attribute="compute_combined_alignment",
        return_value=fake_array,
    )
    artifact = DescriptiveStatsAlignmentArray(
        resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        df_real=mocker.ANY,
        df_synthetic=mocker.ANY,
        cts_features=resource_spec.cts_features,
    )
    _, kwargs = patch_compute.call_args
    pd.testing.assert_frame_equal(kwargs["df_real"], df_real)
    pd.testing.assert_frame_equal(kwargs["df_synthetic"], df_synthetic)
    assert result is fake_array


@pytest.mark.parametrize(
    "artifact_class, statistic",
    [
        (MeanAlignmentArray, DescriptiveStatistic.MEAN),
        (STDAlignmentArray, DescriptiveStatistic.STD),
        (VarianceAlignmentArray, DescriptiveStatistic.VARIANCE),
        (MedianAlignmentArray, DescriptiveStatistic.MEDIAN),
        (FirstQuartileAlignmentArray, DescriptiveStatistic.Q1),
        (ThirdQuartileAlignmentArray, DescriptiveStatistic.Q3),
        (MinAlignmentArray, DescriptiveStatistic.MIN),
        (MaxAlignmentArray, DescriptiveStatistic.MAX),
    ],
)
def test_compute(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    artifact_class: type[TableComparisonArray[NoArtifactHyperparams]],
    statistic: DescriptiveStatistic,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    patch_compute = mocker.patch.object(
        target=TableStatsCalculator,
        attribute="compute_alignment",
        return_value=fake_array,
    )
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        df_real=mocker.ANY,
        df_synthetic=mocker.ANY,
        cts_features=resource_spec.cts_features,
        stat=statistic,
    )
    _, kwargs = patch_compute.call_args
    pd.testing.assert_frame_equal(kwargs["df_real"], df_real)
    pd.testing.assert_frame_equal(kwargs["df_synthetic"], df_synthetic)
    assert result is fake_array
