import pandas as pd

from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.table_comparison.descriptive_stats.calculator import (
    TableStatsCalculator,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.table_comparison._artifacts.base import TableComparisonArray
from artifact_core.table_comparison._registries.arrays import TableComparisonArrayRegistry
from artifact_core.table_comparison._types.arrays import TableComparisonArrays


@TableComparisonArrayRegistry.register_artifact(
    artifact_type=TableComparisonArrays.DESCRIPTIVE_STATS_ALIGNMENT
)
class DescriptiveStatsAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_combined_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
        )


@TableComparisonArrayRegistry.register_artifact(artifact_type=TableComparisonArrays.MEAN_ALIGNMENT)
class MeanAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            stat=DescriptiveStatistic.MEAN,
        )


@TableComparisonArrayRegistry.register_artifact(artifact_type=TableComparisonArrays.STD_ALIGNMENT)
class STDAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            stat=DescriptiveStatistic.STD,
        )


@TableComparisonArrayRegistry.register_artifact(
    artifact_type=TableComparisonArrays.VARIANCE_ALIGNMENT
)
class VarianceAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            stat=DescriptiveStatistic.VARIANCE,
        )


@TableComparisonArrayRegistry.register_artifact(
    artifact_type=TableComparisonArrays.MEDIAN_ALIGNMENT
)
class MedianAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            stat=DescriptiveStatistic.MEDIAN,
        )


@TableComparisonArrayRegistry.register_artifact(
    artifact_type=TableComparisonArrays.FIRST_QUARTILE_ALIGNMENT
)
class FirstQuartileAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            stat=DescriptiveStatistic.Q1,
        )


@TableComparisonArrayRegistry.register_artifact(
    artifact_type=TableComparisonArrays.THIRD_QUARTILE_ALIGNMENT
)
class ThirdQuartileAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            stat=DescriptiveStatistic.Q3,
        )


@TableComparisonArrayRegistry.register_artifact(artifact_type=TableComparisonArrays.MIN_ALIGNMENT)
class MinAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            stat=DescriptiveStatistic.MIN,
        )


@TableComparisonArrayRegistry.register_artifact(artifact_type=TableComparisonArrays.MAX_ALIGNMENT)
class MaxAlignmentArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TableStatsCalculator.compute_alignment(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            stat=DescriptiveStatistic.MAX,
        )
