from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Plot
from artifact_core.regression._resources import RegressionArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class RegressionPlotType(
    ArtifactType[RegressionArtifactResourcesBase, Plot, ArtifactHyperparamsT]
): ...


class RegressionPlots(ArtifactCatalog):
    PREDICTED_VS_TRUE = RegressionPlotType(hyperparams_class=NoArtifactHyperparams)
    RESIDUALS_VS_PREDICTED = RegressionPlotType(hyperparams_class=NoArtifactHyperparams)
    RESIDUAL_PDF = RegressionPlotType(hyperparams_class=NoArtifactHyperparams)
    RESIDUAL_QQ = RegressionPlotType(hyperparams_class=NoArtifactHyperparams)
    ABSOLUTE_ERROR_CDF = RegressionPlotType(hyperparams_class=NoArtifactHyperparams)
    TRUE_AND_PREDICTED_PDF = RegressionPlotType(hyperparams_class=NoArtifactHyperparams)
