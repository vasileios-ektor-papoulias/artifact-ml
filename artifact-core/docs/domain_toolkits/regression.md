# Regression Toolkit

<p align="center">
  <img src="../../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

The [`artifact-core`](https://github.com/vasileios-ektor-papoulias/artifact-ml/tree/main/artifact-core) regression toolkit evaluates models that predict a number for each item, for example the price of a house.

The number to predict is called the target. An engine evaluates one target.

## Usage Sketch

```python
from artifact_core.regression import (
    RegressionEngine,
    RegressionPlots,
    RegressionScores,
    TargetSpec,
)

spec = TargetSpec(target_name="price")
engine = RegressionEngine.build(resource_spec=spec)

true = {0: 210.0, 1: 340.0, 2: 275.0, 3: 180.0}
predicted = {0: 200.0, 1: 360.0, 2: 270.0, 3: 185.0}

mae = engine.produce_regression_score(
    score_type=RegressionScores.MAE,
    true=true,
    predicted=predicted,
)

predicted_vs_true_plot = engine.produce_regression_plot(
    plot_type=RegressionPlots.PREDICTED_VS_TRUE,
    true=true,
    predicted=predicted,
)
```

The mean absolute error is 10: on average, a prediction is 10 away from the true value.

<p align="center">
  <img src="../../assets/regression_predicted_vs_true.png" width="500" alt="Predicted vs True Values Artifact">
</p>

## Input

`true` and `predicted` map the identifier of each item to a number. They hold the same identifiers. A value that is missing or infinite raises an error, as does an identifier that appears more than once, for example in the index of a pandas Series.

The specification holds the name of the target. The plots that show true or predicted values name it. Without a name, the target is called `target`.

## Terms

**Residual.** The true value minus the predicted one. It is positive if the prediction is too low. All artifacts of this toolkit use this sign.

**Absolute error.** The size of the residual, without its sign.

**Variance.** The mean of the squared distances of the values from their mean. It is 0 if all values are equal.

**Quantile.** The 0.9 quantile of some values is the number that 90% of them do not exceed. The 0.5 quantile is the median.

**Correlation.** A number between -1 and 1 that says how closely two lists of numbers move together. The Pearson correlation is 1 or -1 if the points lie on a straight line. The Spearman correlation compares only the order of the values.

**Normal distribution.** The bell curve. The standard one has mean 0 and standard deviation 1.

**Density.** The range of the values is cut into bins of equal width. The density of a bin is its share of the items divided by its width. The smoothed density is a curve drawn through the same values.

**Target with a single value.** If all true values are equal, or differ only by rounding, there is no variance to explain: `R2`, `EXPLAINED_VARIANCE`, `PEARSON_CORRELATION` and `SPEARMAN_CORRELATION` are NaN. The two correlations are also NaN if this holds for the predicted values.

## Supported Artifacts

### Scores

- `MAE` — Mean absolute error.
- `MSE` — Mean squared error: the mean of the squared residuals. Large errors weigh more than in `MAE`.
- `RMSE` — Root mean squared error: the square root of `MSE`, in the unit of the target.
- `MEDIAN_ABSOLUTE_ERROR` — Median of the absolute errors. A few large errors hardly change it.
- `MAX_ERROR` — Largest absolute error.
- `MEAN_ERROR` — Mean of the residuals. It is positive if the predictions are too low on average, and negative if they are too high.
- `R2` — Coefficient of determination: 1 for a perfect prediction, 0 for a model that always predicts the mean of the true values, and below 0 for a worse one.
- `EXPLAINED_VARIANCE` — Like `R2`, but an error that is the same for all items does not count.
- `MAPE` — Mean absolute percentage error: the mean of the absolute errors, each divided by the size of the true value. 0.1 stands for 10%. NaN if a true value is 0.
- `PEARSON_CORRELATION` — Pearson correlation of the true and the predicted values.
- `SPEARMAN_CORRELATION` — Spearman correlation of the true and the predicted values.

### Arrays

Each plot has an array with the numbers that the plot draws.

| Array | One row for each | Columns |
| --- | --- | --- |
| `PREDICTED_VS_TRUE` | item | true value, predicted value |
| `RESIDUALS_VS_PREDICTED` | item | predicted value, residual |
| `RESIDUAL_PDF` | bin | series (always 0), left edge of the bin, right edge, density, smoothed density at the centre of the bin |
| `RESIDUAL_QQ` | item, by rising residual | quantile of the standard normal distribution, residual |
| `ABSOLUTE_ERROR_CDF` | distinct absolute error, by rising value | series (always 0), absolute error, share of the items up to it |
| `TRUE_AND_PREDICTED_PDF` | bin of each series | series (0: true values, 1: predicted values), left edge of the bin, right edge, density, smoothed density at the centre of the bin |

- The smoothed density of a series is NaN if all its values are equal. Values that differ only by rounding count as equal. For residuals, the rounding error is that of the true and predicted values they come from. The line in the plot is the same smoothed density, calculated at 200 points.
- In `RESIDUAL_QQ`, the residual at place `i` of `n` is set against the quantile at `(i - 0.5) / n`.

```python
from artifact_core.regression import RegressionArrays, RegressionEngine, TargetSpec

engine = RegressionEngine.build(resource_spec=TargetSpec(target_name="price"))

residuals_vs_predicted = engine.produce_regression_array(
    array_type=RegressionArrays.RESIDUALS_VS_PREDICTED,
    true={0: 210.0, 1: 340.0},
    predicted={0: 200.0, 1: 360.0},
)

predicted_values, residuals = residuals_vs_predicted.T
```

### Plots

- `PREDICTED_VS_TRUE` — One point for each item. The points of a perfect prediction lie on the line.
- `RESIDUALS_VS_PREDICTED` — One point for each item. A pattern in the points, such as a curve or a funnel, shows a kind of error that the model makes again and again.
- `RESIDUAL_PDF` — Density of the residuals.
- `RESIDUAL_QQ` — Normal quantile plot: the residuals against the values that a normal distribution would have at the same places. If the residuals follow a normal distribution, the points lie close to the line.
- `ABSOLUTE_ERROR_CDF` — For each absolute error, the share of the items whose error is not larger.
- `TRUE_AND_PREDICTED_PDF` — Densities of the true and of the predicted values, one over the other.

### Score Collections

- `RESIDUAL_STATS` — Statistics of the residuals. The keys are the names of the statistics, e.g. `mean`. The variance and the standard deviation (`std`) divide by the number of items less one.
- `ABSOLUTE_ERROR_QUANTILES` — Quantiles of the absolute error. The keys are the quantiles, e.g. `0.9`.
- `MAE_BY_TRUE_VALUE_BIN` — Mean absolute error of the items with low, middle and high true values. The true values are split at their quantiles into `n_bins` bins that hold about the same number of items. The keys are `BIN_1` for the lowest values, `BIN_2` and so on. Equal values are in the same bin, so a bin can be empty. Its score is NaN.

The toolkit has no array collections and no plot collections of its own. You can add some as [custom artifacts](../user_guide.md#implementing-custom-artifacts).

## Hyperparameters

The following artifacts take hyperparameters. You can set them [in a configuration file or for a single call](../user_guide.md#configuring-artifact-hyperparameters).

| Artifact | Hyperparameters class | Hyperparameters | Default |
| --- | --- | --- | --- |
| `RESIDUAL_STATS` | `ResidualStatsHyperparams` | `stat_types`: list of `DescriptiveStatistic` | all |
| `ABSOLUTE_ERROR_QUANTILES` | `AbsoluteErrorQuantilesHyperparams` | `quantiles`: list of numbers from 0 to 1 | 0.5, 0.75, 0.9, 0.95, 0.99 |
| `MAE_BY_TRUE_VALUE_BIN` | `TrueValueBinsHyperparams` | `n_bins`: whole number of at least 1 | 4 |

The classes are imported from `artifact_core.regression.hyperparams`.

`DescriptiveStatistic` is an enumeration, imported from the same module: `MEAN`, `STD`, `VARIANCE`, `MEDIAN`, `Q1`, `Q3`, `MIN`, `MAX`. In a configuration file, its values are written as strings (e.g. `"MEDIAN"`).
