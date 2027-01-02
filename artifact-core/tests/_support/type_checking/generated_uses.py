from collections.abc import Iterator
from typing import NamedTuple


class EngineMethods(NamedTuple):
    engine: str
    resources: str
    prefix: str
    inputs: dict[str, str]


ENGINE_METHODS = [
    EngineMethods(
        engine="ToolkitEngine",
        resources="ToolkitResources",
        prefix="",
        inputs={"resources": "ToolkitResources"},
    ),
    EngineMethods(
        engine="ToolkitDatasetComparisonEngine",
        resources="ToolkitDatasetComparisonResources",
        prefix="dataset_comparison_",
        inputs={"dataset_real": "ToolkitResources", "dataset_synthetic": "ToolkitResources"},
    ),
    EngineMethods(
        engine="ToolkitClassificationEngine",
        resources="ToolkitClassificationResources",
        prefix="classification_",
        inputs={
            "true_class_store": "BinaryClassStore",
            "classification_results": "BinaryClassificationResults",
        },
    ),
    EngineMethods(
        engine="BinaryClassificationEngine",
        resources="ToolkitClassificationResources",
        prefix="binary_classification_",
        inputs={
            "true": "Mapping[int, str]",
            "predicted": "Mapping[int, str]",
            "probs_pos": "Mapping[int, float]",
        },
    ),
    EngineMethods(
        engine="MulticlassClassificationEngine",
        resources="ToolkitMulticlassClassificationResources",
        prefix="multiclass_classification_",
        inputs={
            "true": "Mapping[int, str]",
            "predicted": "Mapping[int, str]",
            "probs": "Mapping[int, list[float]]",
        },
    ),
    EngineMethods(
        engine="ToolkitRegressionEngine",
        resources="ToolkitRegressionResources",
        prefix="generic_regression_",
        inputs={"true_store": "TargetStore", "predicted_store": "TargetStore"},
    ),
    EngineMethods(
        engine="RegressionEngine",
        resources="ToolkitRegressionResources",
        prefix="regression_",
        inputs={"true": "Mapping[int, float]", "predicted": "Mapping[int, float]"},
    ),
]
RESULTS = {
    "score": "Score",
    "array": "Array",
    "plot": "Plot",
    "score_collection": "ScoreCollection",
    "array_collection": "ArrayCollection",
    "plot_collection": "PlotCollection",
}
MEAN = "MeanHyperparams(trim=0.1)"
SPREAD = "SpreadHyperparams(block=5)"
MAPPING = "{'trim': 0.1}"


class GeneratedUse(NamedTuple):
    name: str
    statement: str
    is_accepted: bool


def _generate_uses(methods: EngineMethods, modality: str) -> Iterator[GeneratedUse]:
    result = RESULTS[modality]
    other_result = "Array" if modality == "plot" else "Plot"
    method = f"produce_{methods.prefix}{modality}"
    artifact_types = {
        "mean": f"ArtifactType[{methods.resources}, {result}, MeanHyperparams]",
        "other_kind": f"ArtifactType[{methods.resources}, {other_result}, MeanHyperparams]",
        "other_toolkit": f"ArtifactType[OtherToolkitResources, {result}, MeanHyperparams]",
    }
    parameters = ", ".join(
        f"{name}: {annotation}" for name, annotation in (artifact_types | methods.inputs).items()
    )
    inputs = ", ".join(f"{name}={name}" for name in methods.inputs)
    for name, artifact_type, hyperparams, is_accepted in [
        ("artifact_type", "mean", None, True),
        ("artifact_type_with_hyperparams", "mean", MEAN, True),
        ("hyperparams_of_another_artifact", "mean", SPREAD, False),
        ("mapping_as_hyperparams", "mean", MAPPING, False),
        ("string_as_artifact_type", "'MEAN'", None, False),
        ("artifact_type_of_another_kind", "other_kind", None, False),
        ("artifact_type_of_another_kind_with_hyperparams", "other_kind", MEAN, False),
        ("artifact_type_of_another_toolkit", "other_toolkit", None, False),
    ]:
        arguments = f"{modality}_type={artifact_type}, {inputs}"
        if hyperparams is not None:
            arguments = f"{arguments}, hyperparams={hyperparams}"
        yield GeneratedUse(
            name=f"{method}-{name}",
            statement=(
                f"def _(engine: {methods.engine}, {parameters}) -> None: "
                f"assert_type(engine.{method}({arguments}), {result})"
            ),
            is_accepted=is_accepted,
        )


GENERATED_IMPORTS = [
    "from collections.abc import Mapping",
    "from typing import assert_type",
    "from artifact_core.binary_classification import BinaryClassificationEngine",
    "from artifact_core.multiclass_classification import MulticlassClassificationEngine",
    "from artifact_core.regression import RegressionEngine",
    "from artifact_core.typing import *",
    "from tests._support.type_checking.toolkit import *",
]
GENERATED_USES = [
    use
    for methods in ENGINE_METHODS
    for modality in RESULTS
    for use in _generate_uses(methods=methods, modality=modality)
]
