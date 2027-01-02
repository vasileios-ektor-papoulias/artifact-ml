+++
title = "Each toolkit of artifact-core has the same parts"
kind = "require"
area = "core-toolkits"
paths = [
    "__init__.py",
    "hyperparams/__init__.py",
    "spi/__init__.py",
    "_types/scores.py",
    "_types/arrays.py",
    "_types/plots.py",
    "_types/score_collections.py",
    "_types/array_collections.py",
    "_types/plot_collections.py",
    "_registries/scores.py",
    "_registries/arrays.py",
    "_registries/plots.py",
    "_registries/score_collections.py",
    "_registries/array_collections.py",
    "_registries/plot_collections.py",
    "_hyperparams/",
    "_artifacts/base.py",
    "_engine/engine.py",
    "_config/raw.json",
    "_config/parsed.py",
    "_resources.py",
]
+++

A toolkit is the set of artifacts for one kind of validation task. Each is a folder of
`artifact_core` with the same parts, so whoever knows one finds their way in the next.

What users import:

| Package | Holds |
| --- | --- |
| the toolkit itself | the engine, the types of its artifacts and the spec that describes the data |
| `hyperparams` | the hyperparameters of its artifacts |
| `spi` | the base classes and registries for writing an artifact of one's own |

A toolkit whose results are more than numbers, arrays and plots exports their types in
`collections`.

What they do not:

| Internal part | Holds |
| --- | --- |
| `_types` | the names of the artifacts, a module for each of the six kinds |
| `_registries` | what ties a name to its class, a module for each kind |
| `_hyperparams` | the hyperparameters, laid out like `_artifacts`: those of an artifact are in the module of the same folder and name |
| `_artifacts` | the base classes, and the artifacts in a folder for each kind that has any |
| `_engine` | the calls that users make |
| `_config` | the default hyperparameters, `raw.json`, and the code that reads them |
| `_resources.py` | the data that every artifact of the toolkit computes from |

Hyperparameters that several artifacts take are in the module of one of them.

What several toolkits share is in `_domains`, and calculators and plotters are in `_libs`. No
toolkit imports another.
