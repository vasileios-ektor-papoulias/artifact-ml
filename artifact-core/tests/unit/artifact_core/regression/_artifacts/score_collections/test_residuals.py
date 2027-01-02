import pytest
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.regression._artifacts.score_collections.residuals import (
    AbsoluteErrorQuantiles,
    MAEByTrueValueBin,
    ResidualStats,
)
from artifact_core.regression._hyperparams.score_collections.residuals import (
    AbsoluteErrorQuantilesHyperparams,
    ResidualStatsHyperparams,
    TrueValueBinsHyperparams,
)
from artifact_core.regression._resources import RegressionArtifactResources


def test_compute_residual_stats(
    resource_spec: TargetSpecProtocol, resources: RegressionArtifactResources
) -> None:
    artifact = ResidualStats(
        resource_spec=resource_spec,
        hyperparams=ResidualStatsHyperparams(
            stat_types=[DescriptiveStatistic.MEAN, DescriptiveStatistic.MAX]
        ),
    )
    assert artifact.compute(resources=resources) == pytest.approx({"mean": -0.5, "max": 1})


def test_compute_absolute_error_quantiles(
    resource_spec: TargetSpecProtocol, resources: RegressionArtifactResources
) -> None:
    artifact = AbsoluteErrorQuantiles(
        resource_spec=resource_spec,
        hyperparams=AbsoluteErrorQuantilesHyperparams(quantiles=[0.5, 0.9]),
    )
    assert artifact.compute(resources=resources) == pytest.approx({"0.5": 1, "0.9": 1.7})


def test_compute_mae_by_true_value_bin(
    resource_spec: TargetSpecProtocol, resources: RegressionArtifactResources
) -> None:
    artifact = MAEByTrueValueBin(
        resource_spec=resource_spec, hyperparams=TrueValueBinsHyperparams(n_bins=2)
    )
    assert artifact.compute(resources=resources) == pytest.approx({"BIN_1": 0.5, "BIN_2": 1.5})
