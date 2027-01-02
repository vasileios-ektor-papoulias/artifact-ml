from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array
from artifact_core.table_comparison._hyperparams.plots.correlations import (
    CorrelationHeatmapJuxtapositionPlotHyperparams,
)
from artifact_core.table_comparison._hyperparams.plots.pca import PCAJuxtapositionPlotHyperparams
from artifact_core.table_comparison._hyperparams.plots.truncated_svd import (
    TruncatedSVDJuxtapositionPlotHyperparams,
)
from artifact_core.table_comparison._hyperparams.plots.tsne import TSNEJuxtapositionPlotHyperparams
from artifact_core.table_comparison._resources import TableComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class TableComparisonArrayType(
    ArtifactType[TableComparisonArtifactResources, Array, ArtifactHyperparamsT]
): ...


class TableComparisonArrays(ArtifactCatalog):
    PDF = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """The densities of all features, one feature after the other.

    Columns: number of the feature, series, left edge, right edge, density, smoothed density at the
    centre of the bin. Series 0 is the real data, series 1 the synthetic data. A row is a bin of a
    continuous feature or a category of a categorical one. A category has its number as both edges,
    its share of the items as density and NaN as smoothed density, as has a series whose values are
    all equal. Features and categories are numbered in the order of the resource specification.
    """
    CDF = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """The cumulative distributions of all continuous features, one feature after the other.

    One row for each distinct value of a series. Columns: number of the feature, series, value,
    share of the items up to the value. Series 0 is the real data, series 1 the synthetic data.
    Items without a value have no row and count in the share. Features are numbered in
    the order of the resource specification.
    """
    DESCRIPTIVE_STATS_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """The descriptive statistics of all continuous features, one statistic after the other.

    Columns: number of the statistic, real, synthetic. Statistics: 0 mean, 1 standard deviation,
    2 variance, 3 median, 4 first quartile, 5 third quartile, 6 minimum, 7 maximum. Each has one
    row for each continuous feature, in the order of the resource specification.
    """
    MEAN_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: mean in the real data, mean in the synthetic data.
    """
    STD_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: standard deviation in the real data, standard deviation in the synthetic data.
    """
    VARIANCE_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: variance in the real data, variance in the synthetic data.
    """
    MEDIAN_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: median in the real data, median in the synthetic data.
    """
    FIRST_QUARTILE_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: first quartile in the real data, first quartile in the synthetic data.
    """
    THIRD_QUARTILE_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: third quartile in the real data, third quartile in the synthetic data.
    """
    MIN_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: minimum in the real data, minimum in the synthetic data.
    """
    MAX_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: maximum in the real data, maximum in the synthetic data.
    """
    CORRELATION_HEATMAP_JUXTAPOSITION = TableComparisonArrayType(
        hyperparams_class=CorrelationHeatmapJuxtapositionPlotHyperparams
    )
    """Three matrices of pairwise correlations, one after the other.

    Columns: number of the matrix, then one for each feature. Matrices: 0 real data, 1 synthetic
    data, 2 absolute difference of the two. Each has one row for each feature. Features are in the
    order of the resource specification.
    """
    PCA_JUXTAPOSITION = TableComparisonArrayType(hyperparams_class=PCAJuxtapositionPlotHyperparams)
    """One row for each item: first the real data, then the synthetic data.

    Columns: first coordinate, second coordinate, series. Series 0 is the real data, series 1 the
    synthetic data. The components are those of the real data. No rows if the projection fails.
    """
    TRUNCATED_SVD_JUXTAPOSITION = TableComparisonArrayType(
        hyperparams_class=TruncatedSVDJuxtapositionPlotHyperparams
    )
    """One row for each item: first the real data, then the synthetic data.

    Columns: first coordinate, second coordinate, series. Series 0 is the real data, series 1 the
    synthetic data. The components are those of the real data. No rows if the projection fails.
    """
    TSNE_JUXTAPOSITION = TableComparisonArrayType(
        hyperparams_class=TSNEJuxtapositionPlotHyperparams
    )
    """One row for each item: first the real data, then the synthetic data.

    Columns: first coordinate, second coordinate, series. Series 0 is the real data, series 1 the
    synthetic data. Both are mapped together. No rows if the projection fails.
    """
