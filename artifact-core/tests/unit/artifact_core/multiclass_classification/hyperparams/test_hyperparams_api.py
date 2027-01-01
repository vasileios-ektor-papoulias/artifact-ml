def test_public_api_exports() -> None:
    import artifact_core.multiclass_classification.hyperparams as module

    expected_all = [
        "ClassAverageHyperparams",
        "ConfusionMatrixCollectionHyperparams",
        "ConfusionMatrixHyperparams",
        "GroundTruthProbStatsHyperparams",
        "TopKAccuracyHyperparams",
        "ClassAverage",
        "ConfusionMatrixNormalizationStrategy",
        "DescriptiveStatistic",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
