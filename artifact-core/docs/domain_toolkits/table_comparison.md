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
    TableComparisonScoreCollectionType,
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
    score_collection_type=TableComparisonScoreCollectionType.JS_DISTANCE,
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
    TableComparisonPlotType,
)

pca_plot = engine.produce_dataset_comparison_plot(
    plot_type=TableComparisonPlotType.PCA_JUXTAPOSITION,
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
    plot_type=TableComparisonPlotType.PDF,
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
| `CORRELATION_HEATMAP_JUXTAPOSITION` | `CorrelationHeatmapJuxtapositionPlotHyperparams` | `categorical_association_type`: `CategoricalAssociationType`<br>`continuous_association_type`: `ContinuousAssociationType` |
| `PCA_JUXTAPOSITION` | `PCAJuxtapositionPlotHyperparams` | `use_categorical`: `bool` |
| `TRUNCATED_SVD_JUXTAPOSITION` | `TruncatedSVDJuxtapositionPlotHyperparams` | `use_categorical`: `bool` |
| `TSNE_JUXTAPOSITION` | `TSNEJuxtapositionPlotHyperparams` | `use_categorical`: `bool`<br>`perplexity`: `float`<br>`learning_rate`: `float` or `"auto"`<br>`max_iter`: `int`<br>`random_state`: `int` |
| `JS_DISTANCE` | `JSDistanceScoresHyperparams` | `n_bins_cts_histogram`: `int`<br>`categorical_only`: `bool` |
| `CORRELATION_HEATMAPS` | `CorrelationHeatmapsHyperparams` | `categorical_association_type`: `CategoricalAssociationType`<br>`continuous_association_type`: `ContinuousAssociationType` |

The classes are imported from `artifact_core.table_comparison.hyperparams`.

Some hyperparameters take their values from an enumeration, imported from the same module:

- `CategoricalAssociationType`: `THEILS_U`, `CRAMERS_V`.
- `ContinuousAssociationType`: `PEARSON`, `SPEARMAN`, `KENDALL`.
- `VectorDistanceMetric`: `L2`, `MAE`, `RMSE`, `COSINE_SIMILARITY`.

In a configuration file, these values are written as strings (e.g. `"CRAMERS_V"`).
