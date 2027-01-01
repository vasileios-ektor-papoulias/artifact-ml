import artifact_experiment.spi.plans as module


def test_public_api_exports() -> None:
    expected_all = [
        "ArtifactPlan",
        "ArtifactPlanBuildContext",
        "CallbackExecutionPlan",
        "HyperparamsOverride",
        "PlanBuildContext",
    ]
    assert sorted(module.__all__) == sorted(expected_all)
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"
