# Table Comparison Toolkit

<p align="center">
  <img src="../../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

The [artifact-core](https://github.com/vasileios-ektor-papoulias/artifact-ml/tree/main/artifact-core) table comparison toolkit offers a comprehensive suite of artifacts for the evaluation of tabular data synthesis experiments.

## Usage Sketch

```python
import pandas as pd

from artifact_core.table_comparison import (
    TableComparisonEngine,
    TableComparisonScoreCollections,
    TabularDataSpec
)

df_real = pd.read_csv("real_data.csv")

df_synthetic = pd.read_csv("synthetic_data.csv")

data_spec = TabularDataSpec.from_df(
    df=df_real, 
    cts_features=continuous_features, 
    cat_features=categorical_features
)

engine = TableComparisonEngine.build(resource_spec=data_spec)

dict_js_distance_per_feature = engine.produce_dataset_comparison_score_collection(
    score_collection_type=TableComparisonScoreCollections.JS_DISTANCE,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
)

dict_js_distance_per_feature
```

<p align="center">
  <img src="../../assets/js_distance.png" width="350" alt="JS Distance Artifact">
</p>

```python
from artifact_core.table_comparison import (
    TableComparisonPlots,
)

pca_plot = engine.produce_dataset_comparison_plot(
    plot_type=TableComparisonPlots.PCA_JUXTAPOSITION,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
)

pca_plot
```

<p align="center">
  <img src="../../assets/pca_comparison.png" width="1000" alt="PCA Projection Artifact">
</p>

```python
pdf_plot = engine.produce_dataset_comparison_plot(
    plot_type=TableComparisonPlots.PDF,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
)

pdf_plot
```

<p align="center">
  <img src="../../assets/pdf_comparison.png" width="1700" alt="PDF Comparison Artifact">
</p>

## Supported Artifacts

### Scores
- `MEAN_JS_DISTANCE`: Average Jensen-Shannon divergence over all features.
- `CORRELATION_DISTANCE`: Distance between correlation matrices.

### Arrays

Each plot has an array of the same name, which holds the numbers that the plot draws.

| Array | One row for each | Columns |
| --- | --- | --- |
| `PDF` | feature, series and bin or category | number of the feature, series, left edge of the bin, right edge, density, smoothed density at the centre of the bin |
| `CDF` | continuous feature, series and distinct value | number of the feature, series, value, share of the items up to the value |
| `DESCRIPTIVE_STATS_ALIGNMENT` | statistic and continuous feature | number of the statistic, real, synthetic |
| `MEAN_ALIGNMENT`<br>`STD_ALIGNMENT`<br>`VARIANCE_ALIGNMENT`<br>`MEDIAN_ALIGNMENT`<br>`FIRST_QUARTILE_ALIGNMENT`<br>`THIRD_QUARTILE_ALIGNMENT`<br>`MIN_ALIGNMENT`<br>`MAX_ALIGNMENT` | continuous feature | real, synthetic |
| `CORRELATION_HEATMAP_JUXTAPOSITION` | matrix and feature | number of the matrix, then one for each feature |
| `PCA_JUXTAPOSITION`<br>`TRUNCATED_SVD_JUXTAPOSITION`<br>`TSNE_JUXTAPOSITION` | item | first coordinate, second coordinate, series |

An array holds numbers only, so it numbers what has a name:

- **Series**: 0 is the real data, 1 the synthetic data.
- **Features** and the **categories** of a feature: 0, 1, 2 and so on, in the order of the resource specification (`data_spec.features`, `data_spec.cat_unique_map`).
- **Statistics**: 0 mean, 1 standard deviation, 2 variance, 3 median, 4 first quartile, 5 third quartile, 6 minimum, 7 maximum.
- **Matrices**: 0 real data, 1 synthetic data, 2 absolute difference.

Rows and columns without a number are in the order of `data_spec.features`, or of `data_spec.cts_features` where only continuous features have one.

In `PDF`, a category has its number as both edges, its share of the items as density, and NaN as smoothed density. The smoothed density is also NaN for a series whose values are all equal, or differ only by rounding. The lines in the plot are the same smoothed density, calculated at 200 points.

The values are those before the plot scales its axes: `MEAN_ALIGNMENT` holds the means, while its plot draws the logarithms of their absolute values.

```python
mean_alignment = engine.produce_dataset_comparison_array(
    array_type=TableComparisonArrays.MEAN_ALIGNMENT,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
)

means_real, means_synthetic = mean_alignment.T
```

### Plots
- `PDF`: Overlaid probability density (or mass) plots for real and synthetic data.
- `CDF`: Overlaid cumulative distribution plots for real and synthetic data.
- `DESCRIPTIVE_STATS_ALIGNMENT`: Alignment of descriptive statistics between real and synthetic data.
- `MEAN_ALIGNMENT`: Alignment of means between real and synthetic data.
- `STD_ALIGNMENT`: Alignment of standard deviations between real and synthetic data.
- `VARIANCE_ALIGNMENT`: Alignment of variances between real and synthetic data.
- `MEDIAN_ALIGNMENT`: Alignment of medians between real and synthetic data.
- `FIRST_QUARTILE_ALIGNMENT`: Alignment of first quartiles between real and synthetic data.
- `THIRD_QUARTILE_ALIGNMENT`: Alignment of third quartiles between real and synthetic data.
- `MIN_ALIGNMENT`: Alignment of minimum values between real and synthetic data.
- `MAX_ALIGNMENT`: Alignment of maximum values between real and synthetic data.
- `CORRELATION_HEATMAP_JUXTAPOSITION`: Juxtaposed correlation matrix heatmaps for real and synthetic data.
- `PCA_JUXTAPOSITION`: Real and synthetic data side by side, on the two principal axes of the real data.
- `TRUNCATED_SVD_JUXTAPOSITION`: Real and synthetic data side by side, on the two leading singular directions of the real data.
- `TSNE_JUXTAPOSITION`: Real and synthetic data side by side, on one t-SNE map of both.

### Score Collections
- `JS_DISTANCE`: Collection of Jensen-Shannon distances for all features.

### Array Collections

Each collection of plots has a collection of arrays with the same name and keys: `PDF`, `CDF` and `CORRELATION_HEATMAPS`.

- `PDF`: One array for each feature. A continuous feature has one row for each series and bin, with the columns series, left edge, right edge, density and smoothed density. A categorical feature has one row for each series and category, with the columns series, number of the category and share of the items.
- `CDF`: One array for each continuous feature, with one row for each distinct value of a series and the columns series, value and share of the items up to the value.
- `CORRELATION_HEATMAPS`: Matrices of the correlations in the real data, of those in the synthetic data, and of the absolute difference of the two. Rows and columns are the features.
- `MEAN_JUXTAPOSITION`: Juxtaposition of real and synthetic mean values for all continuous features.
- `STD_JUXTAPOSITION`: Juxtaposition of real and synthetic standard deviations for all continuous features.
- `VARIANCE_JUXTAPOSITION`: Juxtaposition of real and synthetic variances for all continuous features.
- `MEDIAN_JUXTAPOSITION`: Juxtaposition of real and synthetic median values for all continuous features.
- `FIRST_QUARTILE_JUXTAPOSITION`: Juxtaposition of real and synthetic first quartile values for all continuous features.
- `THIRD_QUARTILE_JUXTAPOSITION`: Juxtaposition of real and synthetic third quartile values for all continuous features.
- `MIN_JUXTAPOSITION`: Juxtaposition of real and synthetic minimum values for all continuous features.
- `MAX_JUXTAPOSITION`: Juxtaposition of real and synthetic maximum values for all continuous features.

### Plot Collections
- `PDF`: Collection of overlaid (real & synthetic) PDF plots for all features.
- `CDF`: Collection of overlaid (real & synthetic) CDF plots for all features.
- `CORRELATION_HEATMAPS`: Correlation matrix heatmaps for real and synthetic data.

## Hyperparameters

The following artifacts take hyperparameters. You can set them [in a configuration file or for a single call](../user_guide.md#configuring-artifact-hyperparameters).

| Artifact | Hyperparameters class | Hyperparameters |
| --- | --- | --- |
| `MEAN_JS_DISTANCE` | `MeanJSDistanceScoreHyperparams` | `n_bins_cts_histogram`: `int`<br>`categorical_only`: `bool` |
| `CORRELATION_DISTANCE` | `CorrelationDistanceScoreHyperparams` | `categorical_association_type`: `CategoricalAssociationType`<br>`continuous_association_type`: `ContinuousAssociationType`<br>`vector_distance_metric`: `VectorDistanceMetric` |
| `CORRELATION_HEATMAP_JUXTAPOSITION`<br>(array and plot) | `CorrelationHeatmapJuxtapositionPlotHyperparams` | `categorical_association_type`: `CategoricalAssociationType`<br>`continuous_association_type`: `ContinuousAssociationType` |
| `PCA_JUXTAPOSITION`<br>(array and plot) | `PCAJuxtapositionPlotHyperparams` | `use_categorical`: `bool` |
| `TRUNCATED_SVD_JUXTAPOSITION`<br>(array and plot) | `TruncatedSVDJuxtapositionPlotHyperparams` | `use_categorical`: `bool` |
| `TSNE_JUXTAPOSITION`<br>(array and plot) | `TSNEJuxtapositionPlotHyperparams` | `use_categorical`: `bool`<br>`perplexity`: `float`<br>`learning_rate`: `float` or `"auto"`<br>`max_iter`: `int`<br>`random_state`: `int` |
| `JS_DISTANCE` | `JSDistanceScoresHyperparams` | `n_bins_cts_histogram`: `int`<br>`categorical_only`: `bool` |
| `CORRELATION_HEATMAPS`<br>(arrays and plots) | `CorrelationHeatmapsHyperparams` | `categorical_association_type`: `CategoricalAssociationType`<br>`continuous_association_type`: `ContinuousAssociationType` |

The classes are imported from `artifact_core.table_comparison.hyperparams`.

Some hyperparameters take their values from an enumeration, imported from the same module:

- `CategoricalAssociationType`: `THEILS_U`, `CRAMERS_V`.
- `ContinuousAssociationType`: `PEARSON`, `SPEARMAN`, `KENDALL`.
- `VectorDistanceMetric`: `L2`, `MAE`, `RMSE`, `COSINE_SIMILARITY`.

In a configuration file, these values are written as strings (e.g. `"CRAMERS_V"`).
