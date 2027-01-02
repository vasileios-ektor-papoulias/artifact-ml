# Multiclass Classification Toolkit

<p align="center">
  <img src="../../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

The [`artifact-core`](https://github.com/vasileios-ektor-papoulias/artifact-ml/tree/main/artifact-core) multiclass classification toolkit evaluates models that assign one of several classes to each item, for example the kind of animal in a picture.

If there are two classes and one of them is the one you look for, use the [binary classification toolkit](binary_classification.md).

## Usage Sketch

```python
from artifact_core.multiclass_classification import (
    ClassSpec,
    MulticlassClassificationEngine,
    MulticlassClassificationPlots,
    MulticlassClassificationScores,
)

spec = ClassSpec(class_names=["bird", "cat", "dog"])
engine = MulticlassClassificationEngine.build(resource_spec=spec)

true = {0: "bird", 1: "cat", 2: "dog", 3: "dog"}
predicted = {0: "bird", 1: "cat", 2: "cat", 3: "dog"}
probs = {
    0: [0.8, 0.1, 0.1],
    1: [0.2, 0.5, 0.3],
    2: [0.1, 0.6, 0.3],
    3: [0.1, 0.2, 0.7],
}

accuracy = engine.produce_multiclass_classification_score(
    score_type=MulticlassClassificationScores.ACCURACY,
    true=true,
    predicted=predicted,
    probs=probs,
)

confusion_matrix_plot = engine.produce_multiclass_classification_plot(
    plot_type=MulticlassClassificationPlots.CONFUSION_MATRIX_PLOT,
    true=true,
    predicted=predicted,
    probs=probs,
)
```

The accuracy is 0.75: three of four items are right.

<p align="center">
  <img src="../../assets/multiclass_confusion_matrix.png" width="500" alt="Confusion Matrix Artifact">
</p>

## Input

- `true` and `predicted` map the identifier of each item to a class name.
- `probs` maps the identifier of each item to the probabilities of all classes, in the order of `class_names`. They sum to 1, give or take 0.00001.

`probs` is optional. An item without probabilities counts as if the model gave the predicted class a probability of 1. An identifier that is in `probs` but not in `predicted` raises an error. So does an identifier that appears more than once, for example in the index of a pandas Series.

The specification names at least two classes. No name is empty.

## Terms

**Precision, recall and F1 of a class.** Precision is the share of the items predicted as the class that belong to it. Recall is the share of the items of the class that are predicted as such. F1 combines the two into one number, their harmonic mean. It is high only if both are high.

**Confusion matrix.** A table that counts the items of each true class (row) by their predicted class (column). Right predictions are on the diagonal. The matrix can also show shares in place of counts: this is its [normalization](#hyperparameters).

**Decision threshold.** To decide whether an item belongs to one class, its probability of the class is compared with a threshold: an item at or above the threshold counts as the class. The two curves below show what happens as the threshold moves.

**ROC curve** (receiver operating characteristic). For each threshold, the share of the items of the class that are found (true positive rate) against the share of the other items that are wrongly taken for the class (false positive rate). The area under it, the ROC AUC, is 1 for a model that separates the class from the rest and around 0.5 for a random one.

**Precision-recall curve.** For each threshold, the precision against the recall. The area under it is called PR AUC.

**One class against the rest.** All of these compare two groups of items. To calculate them for a class, the toolkit compares it with all other classes together.

**Average.** The scores `PRECISION`, `RECALL`, `F1`, `ROC_AUC` and `PR_AUC` combine the values of the classes into one number. The hyperparameter `average` says how:

| `average` | Meaning |
| --- | --- |
| `MACRO` (default) | The mean of the values of the classes. A rare class counts as much as a common one. |
| `WEIGHTED` | The mean of the values of the classes, each weighted by its number of items. |
| `MICRO` | One value from the decisions of all classes put together. For precision, recall and F1 it equals the accuracy. |

**Ground-truth probability.** The probability that the model gives to the true class of an item.

**Class without items.** A class of the specification that is the true class of no item:

- Its areas under the curves are NaN, and so is their `MACRO` average. The `WEIGHTED` average leaves the class out.
- The arrays of its curves have no rows, and its plots show a note in place of a curve.
- Its recall is 0. `PRECISION`, `RECALL` and `F1` average over the classes that occur as a true or a predicted class.

**Class with all items.** If all items belong to one class, there is no rest to compare it with. Its ROC AUC is NaN, its ROC curve has no rows, and the plot shows a note.

## Supported Artifacts

### Scores

- `ACCURACY` — Share of items whose predicted class is the true one.
- `BALANCED_ACCURACY` — Mean of the recall of the classes that have items.
- `TOP_K_ACCURACY` — Share of items whose true class is among the `k` classes with the highest probabilities. If another class has the same probability as the true class, it goes before it.
- `PRECISION` — Share of the items predicted as a class that belong to it, averaged over the classes.
- `RECALL` — Share of the items of a class that are predicted as such, averaged over the classes.
- `F1` — Harmonic mean of precision and recall of a class, averaged over the classes.
- `MCC` — Matthews correlation coefficient: 1 for a perfect prediction, around 0 for a random one. 0 if all items are of one class or predicted as one class.
- `COHEN_KAPPA` — Cohen's kappa: the agreement of predicted and true classes beyond what chance gives. 1 for a perfect prediction, around 0 for a random one. NaN if all items are of one class and predicted as that class.
- `LOG_LOSS` — Mean of the negative logarithm of the ground-truth probabilities. Lower is better. A probability of 0 counts as a very small number, so that a single item can't make the score infinite: it adds about 36 to the sum.
- `ROC_AUC` — Area under the ROC curve of each class against the rest, averaged over the classes.
- `PR_AUC` — Area under the precision-recall curve of each class against the rest, averaged over the classes.
- `GROUND_TRUTH_PROB_MEAN`, `GROUND_TRUTH_PROB_STD`, `GROUND_TRUTH_PROB_VARIANCE`, `GROUND_TRUTH_PROB_MEDIAN`, `GROUND_TRUTH_PROB_FIRST_QUARTILE`, `GROUND_TRUTH_PROB_THIRD_QUARTILE`, `GROUND_TRUTH_PROB_MIN`, `GROUND_TRUTH_PROB_MAX` — Statistics of the ground-truth probabilities.

### Arrays

Each plot has an array with the numbers that the plot draws.

| Array | One row for each | Columns |
| --- | --- | --- |
| `CONFUSION_MATRIX` | true class | predicted class |
| `GROUND_TRUTH_PROB_PDF` | bin | series (always 0), left edge of the bin, right edge, density, smoothed density at the centre of the bin |

- The classes in the confusion matrix are in the order of the class specification.
- The smoothed density is NaN if all values are equal, or differ only by rounding. The line in the plot is the same smoothed density, calculated at 200 points.

### Plots

- `CONFUSION_MATRIX_PLOT` — Confusion matrix. Right predictions are green, wrong ones red. The array of this plot is `CONFUSION_MATRIX`.
- `GROUND_TRUTH_PROB_PDF` — Density of the ground-truth probabilities.

### Score Collections

One value for each class, under the name of the class:

- `PRECISION_BY_CLASS`, `RECALL_BY_CLASS`, `F1_BY_CLASS` — Precision, recall and F1 of each class.
- `ROC_AUC_BY_CLASS`, `PR_AUC_BY_CLASS` — Areas under the curves of each class against the rest.
- `N_ITEMS_BY_CLASS` — Number of items whose true class it is.

Other collections:

- `GROUND_TRUTH_PROB_STATS` — Statistics of the ground-truth probabilities.

### Array Collections

Each collection of plots has a collection of arrays with the same keys.

| Collection | One array for each | One row for each | Columns |
| --- | --- | --- | --- |
| `CONFUSION_MATRICES` | normalization | true class | predicted class |
| `ROC_CURVES` | class | decision threshold | false positive rate, true positive rate, threshold |
| `PR_CURVES` | class | decision threshold | recall, precision, threshold |

Each curve that has rows has one where no item is predicted to be of the class. Its threshold is infinite.

```python
from artifact_core.multiclass_classification import (
    ClassSpec,
    MulticlassClassificationArrayCollections,
    MulticlassClassificationEngine,
)

spec = ClassSpec(class_names=["bird", "cat", "dog"])
engine = MulticlassClassificationEngine.build(resource_spec=spec)

roc_curves = engine.produce_multiclass_classification_array_collection(
    array_collection_type=MulticlassClassificationArrayCollections.ROC_CURVES,
    true={0: "bird", 1: "cat", 2: "dog"},
    predicted={0: "bird", 1: "dog", 2: "dog"},
    probs={0: [0.8, 0.1, 0.1], 1: [0.1, 0.4, 0.5], 2: [0.1, 0.2, 0.7]},
)

false_positive_rate, true_positive_rate, threshold = roc_curves["cat"].T
```

### Plot Collections

- `CONFUSION_MATRIX_PLOTS` — One confusion matrix for each normalization. The arrays of these plots are `CONFUSION_MATRICES`.
- `ROC_CURVES` — One receiver operating characteristic curve for each class against the rest.
- `PR_CURVES` — One precision-recall curve for each class against the rest.

## Hyperparameters

The following artifacts take hyperparameters. You can set them [in a configuration file or for a single call](../user_guide.md#configuring-artifact-hyperparameters).

| Artifact | Hyperparameters class | Hyperparameters | Default |
| --- | --- | --- | --- |
| `TOP_K_ACCURACY` | `TopKAccuracyHyperparams` | `k`: whole number of at least 1 | 2 |
| `PRECISION`<br>`RECALL`<br>`F1`<br>`ROC_AUC`<br>`PR_AUC` | `ClassAverageHyperparams` | `average`: `ClassAverage` | `MACRO` |
| `CONFUSION_MATRIX`<br>`CONFUSION_MATRIX_PLOT` | `ConfusionMatrixHyperparams` | `normalization`: `ConfusionMatrixNormalizationStrategy` | `NONE` |
| `CONFUSION_MATRICES`<br>`CONFUSION_MATRIX_PLOTS` | `ConfusionMatrixCollectionHyperparams` | `normalization_types`: list of `ConfusionMatrixNormalizationStrategy` | all |
| `GROUND_TRUTH_PROB_STATS` | `GroundTruthProbStatsHyperparams` | `stat_types`: list of `DescriptiveStatistic` | all |

The classes are imported from `artifact_core.multiclass_classification.hyperparams`.

Some hyperparameters take their values from an enumeration, imported from the same module:

- `ClassAverage`: `MACRO`, `WEIGHTED`, `MICRO`.
- `ConfusionMatrixNormalizationStrategy`: `NONE` (numbers of items), `TRUE` (each row sums to 1), `PRED` (each column sums to 1), `ALL` (the whole matrix sums to 1).
- `DescriptiveStatistic`: `MEAN`, `STD`, `VARIANCE`, `MEDIAN`, `Q1`, `Q3`, `MIN`, `MAX`.

In a configuration file, these values are written as strings (e.g. `"WEIGHTED"`).
