# Core Entities

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

## Entities by Layer

[`artifact-core`](https://github.com/vasileios-ektor-papoulias/artifact-ml/tree/main/artifact-core) operates by coordinating the interaction of specialized entities across its three [architectural layers](architecture.md):

### User Interaction Layer

- **ArtifactEngine**: Unified interface for executing validation artifacts declaratively. It delegates artifact instantiation to registries and provides a streamlined entry point for execution.

```python
engine = TableComparisonEngine.build(resource_spec=spec)

pca_plot = engine.produce_dataset_comparison_plot(
    plot_type=TableComparisonPlots.PCA_JUXTAPOSITION,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
)
```

### Framework Infrastructure Layer

- **Artifact**: Abstract computational unit defining the `compute()` method contract. It is generic over its resources, resource specification, hyperparameters, and result type: `Artifact[ArtifactResources, ResourceSpecProtocol, ArtifactHyperparams, Result]`.
  Artifacts are heterogeneous (multi-modal) and categorized by their return type (modality):

    - **Scores** – Single numerical metrics.

    - **Arrays** – Numeric NumPy arrays. Each plot has an array with the numbers that it draws. The page of the [toolkit](domain_toolkits/index.md) says what the rows and columns are.

    - **Plots** – Matplotlib figures used for visualization.

    - **Collections** – Groups of related artifacts (e.g., multiple scores or plots).

- **ArtifactHyperparams**: Configuration objects that parameterize artifact behavior.

- **ResourceSpecProtocol**: Protocol for schema definitions that describe the structural and semantic properties of validation resources (e.g., feature types and data formats for tabular data). Concrete resource specifications (e.g. `TabularDataSpec`) implement this protocol.

- **ArtifactResources**: data containers providing the inputs required for artifact computation. The resources of the classification and regression toolkits hold a resource specification of their own. It has to equal the one of the artifact: otherwise the computation raises an error.  

- **ArtifactType**: The identifier of an artifact. It holds the hyperparameters class of the artifact, and it is generic over the resources, the result type and the hyperparameters: `ArtifactType[ArtifactResources, Result, ArtifactHyperparams]`.

- **ArtifactCatalog**: A class that lists artifact types by name, e.g. `TableComparisonPlots`. An artifact type takes its name from the attribute that it is assigned to. `get_artifact_types()` returns all types of the catalog.

- **ArtifactRegistry**: The management layer that organizes, registers, and instantiates artifacts by type (`ArtifactRegistry[ArtifactResources, ResourceSpecProtocol, Result]`). Each registry groups artifacts sharing compatible resource types, return modalities, and resource specifications.


### External Dependencies

- **Configuration Files**: JSON-based parameter definitions that control artifact behavior.

- **Resource Data**: validation resources that serve as the inputs for artifact computation (e.g., pandas DataFrames for tabular validation tasks).

```mermaid
flowchart LR
    Caller[Caller] --> Engine[ArtifactEngine]
    RS[ResourceSpec] --> Engine
    AT[ArtifactType] --> Engine
    AR[ArtifactResources] --> Engine
    AH[ArtifactHyperparams] -. optional .-> Engine
    Engine --> Registry[ArtifactRegistry]
    Registry --> Artifact[Artifact]
    Engine --> Artifact
    Artifact --> Result((Result))
```

## Entity Integration

**Artifacts** are callables modeling individual validation workflows.

Artifact initialization requires:

- Static metadata characterizing the validation resources---provided as a `ResourceSpec` instance.
- Configuration parameters---provided as an `ArtifactHyperparams` instance.

**Artifact Registries** organize and manage artifacts by domain and modality (i.e., return type).

They serve as lookup tables from which artifacts can be retrieved dynamically.

Registries build artifacts with the hyperparameters provided by the caller. If none are provided, they are read from configuration files.

Artifact retrieval requires:

- The artifact identifier, provided as an `ArtifactType` instance (e.g. `TableComparisonPlots.PDF`).
- The resource specification, provided as a `ResourceSpec` instance.  

**Artifact Engines** orchestrate artifact execution across modalities within a given domain.

They maintain access to all relevant registries, delegate artifact initialization and provide unified execution interfaces for each artifact modality.

Engines are constructed via the `build()` classmethod, which requires:

- A `ResourceSpec` instance describing the available validation resources.

Once built, an engine exposes `produce_*` methods (one for each modality)---e.g. `produce_dataset_comparison_score()` and `produce_dataset_comparison_plot()` for table comparison, or `produce_binary_classification_score()` and `produce_binary_classification_plot()` for binary classification.

When called with an `ArtifactType` and corresponding resources, the engine:

- Retrieves the appropriate artifact instance from the relevant `ArtifactRegistry` (which builds it with the engine's resource specification and with the hyperparameters of the call, or the configured ones if the call provides none).
- Executes the artifact’s validation workflow by calling `artifact.compute(resources=...)` with the provided `ArtifactResources`, and returns the result.