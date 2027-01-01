from artifact_experiment._base.tracking.backend.adapter import RunAdapter


class DummyNativeRun:
    def __init__(self, experiment_id: str, run_id: str):
        self.experiment_id = experiment_id
        self.run_id = run_id
        self.is_active = True


class DummyRunAdapter(RunAdapter[DummyNativeRun]):
    @property
    def experiment_id(self) -> str:
        return self._native_run.experiment_id

    @property
    def run_id(self) -> str:
        return self._native_run.run_id

    @property
    def is_active(self) -> bool:
        return self._native_run.is_active

    def stop(self):
        self._native_run.is_active = False

    @classmethod
    def _build_native_run(cls, experiment_id: str, run_id: str) -> DummyNativeRun:
        return DummyNativeRun(experiment_id=experiment_id, run_id=run_id)
