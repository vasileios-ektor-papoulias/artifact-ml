# Domain Toolkits

<p align="center">
  <img src="../../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

## Toolkit Contents

In line with Artifact-ML's overall organization, `artifact-core` provides distinct [domain toolkits](https://artifact-ml.readthedocs.io/en/latest/domain_toolkits/).

Each toolkit implements its own flavour of all core interfaces.

Thereby, toolkits provide their own:

`ResourceSpec`: schema definitions that describe the structural and semantic properties of validation resources (e.g., feature types and data formats for tabular data).

`ArtifactCatalog`: a class that lists the artifacts of one kind by name, e.g. `TableComparisonPlots`. Each of its members is an `ArtifactType`, which identifies one artifact.

`ArtifactHyperparams`: configuration objects that parameterize artifact behavior.

`ArtifactEngine`: unified interface for executing validation artifacts declaratively.

```python
import pandas as pd

from artifact_core.table_comparison import (
    TableComparisonEngine,
    TableComparisonPlots,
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

pca_plot = engine.produce_dataset_comparison_plot(
    plot_type=TableComparisonPlots.PCA_JUXTAPOSITION,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
)

pca_plot
```

<p align="center">
  <img src="../assets/pca_comparison.png" width="1000" alt="PCA Comparison Artifact">
</p>

## Supported Toolkits

- [Table Comparison Toolkit](table_comparison.md) — toolkit supporting tabular data synthesis workflows.
- [Binary Classification](binary_classification.md) — toolkit supporting binary classification workflows.
- [Multiclass Classification](multiclass_classification.md) — toolkit supporting the evaluation of models that assign one of several classes.
- [Regression](regression.md) — toolkit supporting the evaluation of models that predict a number.