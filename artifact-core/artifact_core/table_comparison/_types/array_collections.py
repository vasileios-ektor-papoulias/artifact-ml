from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core.table_comparison._hyperparams.plot_collections.correlations import (
    CorrelationHeatmapsHyperparams,
)
from artifact_core.table_comparison._resources import TableComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class TableComparisonArrayCollectionType(
    ArtifactType[TableComparisonArtifactResources, ArrayCollection, ArtifactHyperparamsT]
): ...


class TableComparisonArrayCollections(ArtifactCatalog):
    PDF = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    """One array for each feature, under its name.

    A continuous feature has one row for each bin. Columns: series, left edge, right edge, density,
    smoothed density at the centre of the bin. The smoothed density is NaN for a series whose values
    are all equal.

    A categorical feature has one row for each category. Columns: series, number of the category,
    share of the items. Categories are numbered in the order of the resource specification.

    Series 0 is the real data, series 1 the synthetic data.
    """
    CDF = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    """One array for each continuous feature, under its name.

    One row for each distinct value of a series. Columns: series, value, share of the items up to
    the value. Series 0 is the real data, series 1 the synthetic data. Items without a value count
    in the share.
    """
    CORRELATION_HEATMAPS = TableComparisonArrayCollectionType(
        hyperparams_class=CorrelationHeatmapsHyperparams
    )
    """Pairwise correlations under the names `Real`, `Synthetic` and `Absolute Difference`.

    One row and one column for each feature, in the order of the resource specification.
    """
    MEAN_JUXTAPOSITION = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    """One array for each continuous feature, under its name.

    Two values: mean in the real data, mean in the synthetic data.
    """
    STD_JUXTAPOSITION = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    """One array for each continuous feature, under its name.

    Two values: standard deviation in the real data, standard deviation in the synthetic data.
    """
    VARIANCE_JUXTAPOSITION = TableComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    """One array for each continuous feature, under its name.

    Two values: variance in the real data, variance in the synthetic data.
    """
    MEDIAN_JUXTAPOSITION = TableComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    """One array for each continuous feature, under its name.

    Two values: median in the real data, median in the synthetic data.
    """
    FIRST_QUARTILE_JUXTAPOSITION = TableComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    """One array for each continuous feature, under its name.

    Two values: first quartile in the real data, first quartile in the synthetic data.
    """
    THIRD_QUARTILE_JUXTAPOSITION = TableComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    """One array for each continuous feature, under its name.

    Two values: third quartile in the real data, third quartile in the synthetic data.
    """
    MIN_JUXTAPOSITION = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    """One array for each continuous feature, under its name.

    Two values: minimum in the real data, minimum in the synthetic data.
    """
    MAX_JUXTAPOSITION = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    """One array for each continuous feature, under its name.

    Two values: maximum in the real data, maximum in the synthetic data.
    """
