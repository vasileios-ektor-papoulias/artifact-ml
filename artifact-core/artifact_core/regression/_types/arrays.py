from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array
from artifact_core.regression._resources import RegressionArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class RegressionArrayType(
    ArtifactType[RegressionArtifactResourcesBase, Array, ArtifactHyperparamsT]
): ...


class RegressionArrays(ArtifactCatalog):
    PREDICTED_VS_TRUE = RegressionArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each item. Columns: true value, predicted value."""
    RESIDUALS_VS_PREDICTED = RegressionArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each item. Columns: predicted value, residual (true minus predicted)."""
    RESIDUAL_PDF = RegressionArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each bin of the residuals (true minus predicted).

    Columns: series, left edge, right edge, density, smoothed density at the centre of the bin.
    There is one series, number 0. The smoothed density is NaN if all residuals are equal.
    """
    RESIDUAL_QQ = RegressionArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each item, from the lowest to the highest residual.

    Columns: quantile of the standard normal distribution, residual (true minus predicted).
    """
    ABSOLUTE_ERROR_CDF = RegressionArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each distinct absolute error, from the lowest to the highest.

    Columns: series, absolute error, share of the items up to it. There is one series, number 0.
    """
    TRUE_AND_PREDICTED_PDF = RegressionArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each bin of the true and of the predicted values.

    Columns: series, left edge, right edge, density, smoothed density at the centre of the bin.
    Series 0 holds the true values, series 1 the predicted ones. The smoothed density is NaN for a
    series whose values are all equal.
    """
