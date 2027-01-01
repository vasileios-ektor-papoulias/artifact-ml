# Pull Request Examples

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

Two descriptions that follow the [guidelines](pull_requests.md#description). They show the level of detail and the tone. The sections themselves come from the [template](https://github.com/vasileios-ektor-papoulias/artifact-ml/blob/main/.github/PULL_REQUEST_TEMPLATE.md).

## A Bug Fix

Title: `Show both datasets on the same axes and the precision of each threshold`

[On GitHub](https://github.com/vasileios-ektor-papoulias/artifact-ml/pull/105) you see this description with its diagram drawn.

````markdown
## Description

The comparison plots of `artifact-core` show real and synthetic data on the same axes, and the precision-threshold plot shows each precision at its own threshold. Classification resources that contradict each other are refused.

## Changes

Fixed six faults:

| What a user sees | Cause | After this change |
| --- | --- | --- |
| `PCA_JUXTAPOSITION` is the same picture when the synthetic data is shifted. `TRUNCATED_SVD_JUXTAPOSITION` and `TSNE_JUXTAPOSITION` place the datasets on axes that have nothing to do with each other. | `ProjectorBase` fitted a model to each dataset. | PCA and truncated SVD are fitted to the real data and applied to both datasets. t-SNE maps both together. |
| Two panels that look alike can differ by their scale. | Each panel chose its own axis limits. | `ProjectionPlotter` gives both panels the same limits. |
| A category found in one dataset alone is missing from the axes of the other. | Each dataset was one-hot encoded on its own. | Both datasets are encoded together and have the same columns. |
| `TSNE_JUXTAPOSITION` ignores `perplexity`, `learning_rate` and `max_iter`, and looks different on each run. | Only `use_categorical` reached `TSNEProjector`, and there was no seed. | All hyperparameters are used. `random_state` is one of them, 0 by default. |
| `PRECISION_THRESHOLD_CURVE` shows at each threshold the precision of the next one. | `precision_recall_curve` returns one precision more than thresholds, and the plot left out the first instead of the last. | Each threshold shows its own precision. |
| Labels and predictions with different positive classes are accepted, and the scores are wrong. | `ClassificationResourceValidator` compared the names of the classes alone. | It compares the whole class specification: names, positive class and label name. |

## Reason

A comparison plot is there to show where synthetic data departs from real data. A generator whose output is shifted in every feature got a PCA plot that looked perfect. A threshold read from the precision plot gave another precision in use: in the example of the tests, 0.35 showed 0.667 instead of 0.75.

## Solution

`ProjectorBase.project_comparison` is the one entry for a comparison. It encodes both datasets together, splits them again, and leaves it to each projector how they share their axes:

- **`PCAProjector` and `TruncatedSVDProjector`** fit to the real data and transform both. The picture of the real data is then the same whatever it is compared with.
- **`TSNEProjector`** maps both datasets at once, because t-SNE can't place further points on a finished map.

```mermaid
graph LR
    Real[Real data] --> Encode["_preprocess_jointly"]
    Synthetic[Synthetic data] --> Encode
    Encode --> Linear["PCA, truncated SVD: fitted to the real data"]
    Encode --> TSNE["t-SNE: one map of both"]
    Linear --> Plotter["ProjectionPlotter: same limits for both panels"]
    TSNE --> Plotter
    Plotter --> Plot["..._JUXTAPOSITION plot"]
```

Fitting to both datasets was the alternative for PCA. It was turned down because the axes would then depend on the synthetic data, so two generators compared with the same real data would get different pictures of it.

If a projection isn't possible, for example with missing values, both panels say so.

## Affected areas

`core`:

- **Table comparison:** the three projectors, `ProjectorBase`, `ProjectionPlotter`, the artifact, the hyperparameters and the default configuration of `TSNE_JUXTAPOSITION`.
- **Binary classification:** the plotter of the precision-threshold curve, and the validator of classification resources.
- **Documentation:** the page of the table comparison toolkit, and the PCA picture that three pages show.

Plots of a single dataset through `ProjectorBase.project` keep their axes. No score and no array changes.

## Risks

| Case | Before | After |
| --- | --- | --- |
| The three projection plots | a model for each dataset, own axis limits | shared axes and limits, so the picture of the same data changes |
| `PRECISION_THRESHOLD_CURVE` | shifted by one threshold | the curve of the same data changes |
| Resources with another positive class or label name | accepted | `ValueError` with both specifications |
| `TSNEJuxtapositionPlotHyperparams` | no seed | the optional field `random_state` |
| A projector of one's own, derived from `ProjectorBase` | implements `_project` | has to implement `_project_comparison` too |

t-SNE on both datasets together has twice as many points, so it takes longer. This was not measured.

## Test report

**Suite:** `artifact-core` on Python 3.13, 2250 tests passed. CI ran them on Python 3.11.

**The added tests on the code without the fixes:**

- The precision of the example with six items is wrong at 4 of 6 thresholds.
- The panels of two datasets that lie 50 apart have different limits.
- Different positive classes raise no error.
- The tests of `project_comparison` and `random_state` can't run there, because neither exists. These faults were reproduced on the old code instead:

| Tried with 60 rows of three normal features | Before | After |
| --- | --- | --- |
| Synthetic data is the real data moved by (50, -20, 10): largest difference between the coordinates of the two PCA panels | 0.0 | 49.9 |
| t-SNE asked for perplexity 5, learning rate 50 and 300 iterations | used 30, `auto` and 1000 | used 5, 50 and 300 |

**Demos:** both notebooks run from start to end.

**Not tested:** how long t-SNE takes on large tables.

## Supporting documentation

- [Table comparison toolkit](https://github.com/vasileios-ektor-papoulias/artifact-ml/blob/main/artifact-core/docs/domain_toolkits/table_comparison.md)
````

## A Feature

Title: `Let plans override the hyperparameters of their artifacts`

````markdown
## Description

A plan of `artifact-experiment` can override the hyperparameters of its artifacts, so two plans can compute the same artifact with different settings.

## Changes

Added overrides to plans with:

- Two optional hooks for each kind of artifact in `ArtifactPlan`, such as `_get_score_hyperparams_overrides` and `_get_custom_score_hyperparams_overrides`. They map an artifact type to its hyperparameters.
- An optional argument `hyperparams` of the `build_*_callback` methods of `ArtifactCallbackFactory`.
- A check when the plan is created: an override has to belong to an artifact of the plan, and its hyperparameters to that artifact.
- The requirement `artifact-core >=0.4.0,<0.5.0`, the first version that takes hyperparameters with a call.
- A section on overrides in the user guide.

## Reason

Hyperparameters came from the configuration file of a project, which applies to all of its plans. A project that validates a large and a small table could not give t-SNE a lower perplexity for the small one.

## Solution

The plan hands the hyperparameters of an override to its callback factory, and the factory hands them to the registry of `artifact-core`, which builds the artifact with them.

```mermaid
graph LR
    Hooks["_get_*_hyperparams_overrides"] --> Plan["ArtifactPlan"]
    Plan -->|override| Factory["ArtifactCallbackFactory"]
    Factory -->|hyperparams| Registry["ArtifactRegistry of artifact-core"]
    Config["Configuration file"] -->|no override| Registry
    Registry --> Artifact
```

- **An override is complete.** Values that it leaves out are not added from the configuration, so the plan shows everything that applies.
- **Mistakes are found when the plan is created**, and not after hours of training.

## Affected areas

`experiment`: `ArtifactPlan`, `ArtifactCallbackFactory`, the user guide, the page on core entities and the development guide. Plans without overrides use the configured hyperparameters, as before.

## Risks

| Case | Before | After |
| --- | --- | --- |
| Installing beside `artifact-core` 0.3 | works | refused, 0.4 is required |
| A factory of one's own whose `build_*_callback` takes no `hyperparams` | works | works as long as no plan overrides the hyperparameters of its artifact |

An override for an artifact that the plan doesn't list raises a `ValueError`, and hyperparameters of another artifact a `TypeError`.

## Test report

- **Suite:** `artifact-experiment` on Python 3.11, 3.12 and 3.13, 105 tests passed on each, 87 of them added here. They cover the factory and the twelve hooks for every kind of artifact, overrides outside the plan, wrong hyperparameters, and a factory without the argument `hyperparams`.
- **Other packages:** the suites of `artifact-core` and `artifact-torch` pass against this branch.
- **Documentation:** the examples of the added section were run.
- **Not tested:** overrides together with a tracking server.

## Supporting documentation

- [User guide](https://github.com/vasileios-ektor-papoulias/artifact-ml/blob/main/artifact-experiment/docs/user_guide.md)
````
