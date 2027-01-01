# Binary Classification Toolkit

<p align="center">
  <img src="../../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

The [`artifact-core`](https://github.com/vasileios-ektor-papoulias/artifact-ml/tree/main/artifact-core) binary classification toolkit offers a comprehensive suite of artifacts for the evaluation of binary classification experiments.

## Usage Sketch

```python
import pandas as pd

from artifact_core.binary_classification import (
    BinaryClassificationEngine,
    BinaryClassificationPlots,
    BinaryClassSpec
)

true: dict[str, str] = df_classification_results["true"].to_dict()

predicted: dict[str, str] = df_classification_results["predicted"].to_dict()

probs_pos: dict[str, float] = df_classification_results["predicted_prob"].to_dict()

class_spec = BinaryClassSpec(
    class_names=["0", "1"],
    positive_class="1",
    label_name="class"
)

engine = BinaryClassificationEngine.build(resource_spec=class_spec)

score_pdf_plot = engine.produce_binary_classification_plot(
    plot_type=BinaryClassificationPlots.SCORE_PDF,
    true=true,
    predicted=predicted,
    probs_pos=probs_pos,
)

score_pdf_plot
```

<p align="center">
  <img src="../../assets/score_distribution.png" width="600" alt="Score Distribution Artifact">
</p>

```python
roc_plot = engine.produce_binary_classification_plot(
    plot_type=BinaryClassificationPlots.ROC_CURVE,
    true=true,
    predicted=predicted,
    probs_pos=probs_pos,
)

roc_plot
```
<p align="center">
  <img src="../../assets/roc_plot.png" width="600" alt="ROC Artifact">
</p>

## Supported Artifacts

> **Terminology Note** 
> 
> We refer to the model’s *predicted positive probabilities* — the continuous output values representing its confidence before thresholding — as *scores*.
>
> These are **not to be confused with metric scores**, which are scalar evaluation metrics such as accuracy, precision, recall, or ROC_AUC.
>
> Further, we use the term *predicted ground-truth probabilities* to refer to the probabilities the model assigns to the *true (ground-truth)* class for each sample.

### Scores

- `ACCURACY` — Overall classification accuracy.  
- `BALANCED_ACCURACY` — Mean of recall (TPR) and specificity (TNR).  
- `PRECISION` — Positive predictive value (PPV).  
- `NPV` — Negative predictive value.  
- `RECALL` — True positive rate (TPR, sensitivity).  
- `TNR` — True negative rate (specificity).  
- `FPR` — False positive rate.  
- `FNR` — False negative rate.  
- `F1` — Harmonic mean of precision and recall.  
- `MCC` — Matthews correlation coefficient.  
- `ROC_AUC` — Area under the ROC curve.  
- `PR_AUC` — Area under the Precision–Recall curve.
- `GROUND_TRUTH_PROB_MEAN` — Mean of predicted ground-truth probabilities.  
- `GROUND_TRUTH_PROB_STD` — Standard deviation of predicted ground-truth probabilities.  
- `GROUND_TRUTH_PROB_VARIANCE` — Variance of predicted ground-truth probabilities.  
- `GROUND_TRUTH_PROB_MEDIAN` — Median of predicted ground-truth probabilities.  
- `GROUND_TRUTH_PROB_FIRST_QUARTILE` — 25th percentile of predicted ground-truth probabilities.  
- `GROUND_TRUTH_PROB_THIRD_QUARTILE` — 75th percentile of predicted ground-truth probabilities.  
- `GROUND_TRUTH_PROB_MIN` — Minimum predicted ground-truth probability.  
- `GROUND_TRUTH_PROB_MAX` — Maximum predicted ground-truth probability.

### Arrays

Each plot has an array of the same name, which holds the numbers that the plot draws. `CONFUSION_MATRIX_PLOT` has the array `CONFUSION_MATRIX`.

| Array | One row for each | Columns |
| --- | --- | --- |
| `CONFUSION_MATRIX` | true class, positive first | predicted class, positive first |
| `ROC_CURVE` | decision threshold | false positive rate, true positive rate, threshold |
| `PR_CURVE` | decision threshold | recall, precision, threshold |
| `DET_CURVE` | decision threshold | false positive rate, false negative rate, threshold |
| `RECALL_THRESHOLD_CURVE` | decision threshold | threshold, recall |
| `PRECISION_THRESHOLD_CURVE` | decision threshold | threshold, precision |
| `SCORE_PDF` | series and bin | series (0 positive class, 1 negative class), left edge of the bin, right edge, density, smoothed density at the centre of the bin |
| `GROUND_TRUTH_PROB_PDF` | bin | series (always 0), left edge of the bin, right edge, density, smoothed density at the centre of the bin |

- The ROC and PR curves have one row where no sample is predicted positive. Its threshold is infinite.
- The DET curve has one row for all thresholds without a false negative, the highest of them, and one for all thresholds without a false positive, the lowest of them.
- The ROC, DET and recall curves need samples of both classes. Without them, the array has its columns and no rows.
- The smoothed density is NaN for a series whose values are all equal, or differ only by rounding. The line in the plot is the same smoothed density, calculated at 200 points.

```python
from artifact_core.binary_classification import (
    BinaryClassificationArrays,
    BinaryClassificationEngine,
    BinaryClassSpec,
)

spec = BinaryClassSpec(class_names=["no", "yes"], positive_class="yes")
engine = BinaryClassificationEngine.build(resource_spec=spec)

roc_curve = engine.produce_binary_classification_array(
    array_type=BinaryClassificationArrays.ROC_CURVE,
    true={0: "yes", 1: "yes", 2: "no", 3: "no"},
    predicted={0: "yes", 1: "no", 2: "yes", 3: "no"},
    probs_pos={0: 0.9, 1: 0.3, 2: 0.7, 3: 0.1},
)

false_positive_rate, true_positive_rate, threshold = roc_curve.T
```

### Plots

- `CONFUSION_MATRIX_PLOT` — Visual confusion matrix.  
- `ROC_CURVE` — Receiver Operating Characteristic curve.  
- `PR_CURVE` — Precision–Recall curve.  
- `DET_CURVE` — Detection Error Tradeoff curve.  
- `RECALL_THRESHOLD_CURVE` — Recall as a function of decision threshold.  
- `PRECISION_THRESHOLD_CURVE` — Precision as a function of decision threshold.  
- `SCORE_PDF` — Probability density function (PDF) of scores (predicted positive probabilities).  
- `GROUND_TRUTH_PROB_PDF` — PDF of predicted ground-truth probabilities.

### Score Collections

- `NORMALIZED_CONFUSION_COUNTS` — normalized TP/TN/FP/FN counts.  
- `BINARY_PREDICTION_SCORES` — Batched scalar metrics (e.g., precision, recall).  
- `THRESHOLD_VARIATION_SCORES` — Metrics evaluated across decision threshold sweeps (e.g., PR AUC, ROC AUC etc.).  
- `SCORE_STATS` — Score (predicted positive probability) summary statistics.
- `POSITIVE_CLASS_SCORE_STATS` — Score (predicted positive probability) summary statistics restricted to the positive class.  
- `NEGATIVE_CLASS_SCORE_STATS` — Score (predicted positive probability) summary statistics restricted to the negative class.  
- `SCORE_MEANS` — Mean predicted score (positive probability) by split (all, positive, negative).  
- `SCORE_STDS` — Standard deviation of scores (predicted positive probabilities) by split (all, positive, negative).  
- `SCORE_VARIANCES` — Variance of scores (predicted positive probabilities) by split (all, positive, negative).  
- `SCORE_MEDIANS` — Median score (predicted positive probability) by split (all, positive, negative).  
- `SCORE_FIRST_QUARTILES` — 25th percentile of scores (predicted positive probabilities) by split (all, positive, negative).  
- `SCORE_THIRD_QUARTILES` — 75th percentile of scores (predicted positive probabilities) by split (all, positive, negative).  
- `SCORE_MINIMA` — Minimum score (predicted positive probability) by split (all, positive, negative).  
- `SCORE_MAXIMA` — Maximum score (predicted positive probability) by split (all, positive, negative).  
- `GROUND_TRUTH_PROB_STATS` — Summary statistics for predicted ground-truth probabilities.

### Array Collections

Each collection of plots has a collection of arrays with the same keys. `CONFUSION_MATRIX_PLOTS` has the arrays `CONFUSION_MATRICES`, and `SCORE_PDF_PLOTS` has `SCORE_PDFS`.

- `CONFUSION_MATRICES` — Collection of confusion matrices across normalization modes (`none`, `true`, `predicted`, `all`).  
- `THRESHOLD_VARIATION_CURVES` — One array for each curve, with the columns of the array of that curve alone (e.g. `ROC_CURVE`).  
- `SCORE_PDFS` — One array for each split (all, positive, negative), with the columns of `SCORE_PDF` and one series, number 0.

### Plot Collections

- `CONFUSION_MATRIX_PLOTS` — Set of confusion matrix visuals across normalization modes (`none`, `true`, `predicted`, `all`).  
- `THRESHOLD_VARIATION_CURVES` — Metric-vs-threshold curve set (e.g., ROC, PR, DET).  
- `SCORE_PDF_PLOTS` — Score (predicted positive probability) density plots across splits (all, positive, negative).

## Hyperparameters

The following artifacts take hyperparameters. You can set them [in a configuration file or for a single call](../user_guide.md#configuring-artifact-hyperparameters).

| Artifact | Hyperparameters class | Hyperparameters |
| --- | --- | --- |
| `CONFUSION_MATRIX` | `ConfusionMatrixHyperparams` | `normalization`: `ConfusionMatrixNormalizationStrategy` |
| `CONFUSION_MATRIX_PLOT` | `ConfusionMatrixPlotHyperparams` | `normalization`: `ConfusionMatrixNormalizationStrategy` |
| `NORMALIZED_CONFUSION_COUNTS` | `NormalizedConfusionCountsHyperparams` | `normalization`: `ConfusionMatrixNormalizationStrategy` |
| `BINARY_PREDICTION_SCORES` | `BinaryPredictionScoresHyperparams` | `metric_types`: list of `BinaryPredictionMetric` |
| `THRESHOLD_VARIATION_SCORES` | `ThresholdVariationScoresHyperparams` | `metric_types`: list of `ThresholdVariationMetric` |
| `SCORE_STATS`<br>`POSITIVE_CLASS_SCORE_STATS`<br>`NEGATIVE_CLASS_SCORE_STATS` | `ScoreStatsByStatHyperparams` | `stat_types`: list of `DescriptiveStatistic` |
| `SCORE_MEANS`<br>`SCORE_STDS`<br>`SCORE_VARIANCES`<br>`SCORE_MEDIANS`<br>`SCORE_FIRST_QUARTILES`<br>`SCORE_THIRD_QUARTILES`<br>`SCORE_MINIMA`<br>`SCORE_MAXIMA` | `ScoreStatsBySplitHyperparams` | `split_types`: list of `BinarySampleSplit` |
| `GROUND_TRUTH_PROB_STATS` | `GroundTruthProbStatsHyperparams` | `stat_types`: list of `DescriptiveStatistic` |
| `CONFUSION_MATRICES` | `ConfusionMatrixCollectionHyperparams` | `normalization_types`: list of `ConfusionMatrixNormalizationStrategy` |
| `CONFUSION_MATRIX_PLOTS` | `ConfusionMatrixPlotCollectionHyperparams` | `normalization_types`: list of `ConfusionMatrixNormalizationStrategy` |
| `THRESHOLD_VARIATION_CURVES`<br>(arrays and plots) | `ThresholdVariationCurvesHyperparams` | `curve_types`: list of `ThresholdVariationCurveType` |
| `SCORE_PDFS`<br>`SCORE_PDF_PLOTS` | `ScoreDistributionPlotsHyperparams` | `split_types`: list of `BinarySampleSplit` |

The classes are imported from `artifact_core.binary_classification.hyperparams`.

Some hyperparameters take their values from an enumeration, imported from the same module:

- `ConfusionMatrixNormalizationStrategy`: `NONE`, `TRUE`, `PRED`, `ALL`.
- `BinaryPredictionMetric`: `ACCURACY`, `BALANCED_ACCURACY`, `PRECISION`, `NPV`, `RECALL`, `TNR`, `FPR`, `FNR`, `F1`, `MCC`.
- `ThresholdVariationMetric`: `ROC_AUC`, `PR_AUC`.
- `DescriptiveStatistic`: `MEAN`, `STD`, `VARIANCE`, `MEDIAN`, `Q1`, `Q3`, `MIN`, `MAX`.
- `BinarySampleSplit`: `ALL`, `POSITIVE`, `NEGATIVE`.
- `ThresholdVariationCurveType`: `ROC`, `PR`, `DET`, `RECALL_THRESHOLD`, `PRECISION_THRESHOLD`.

In a configuration file, these values are written as strings (e.g. `"ALL"`).
