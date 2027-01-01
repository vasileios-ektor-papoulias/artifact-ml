from abc import abstractmethod

from artifact_torch._base.components.early_stopping.patience import PatienceStopper


class SingleScoreStopper(PatienceStopper[float]):
    @property
    def score_history(self) -> list[float]:
        return [criterion for criterion in self.criterion_history]

    @property
    def latest_score(self) -> float | None:
        if self.latest_criterion is not None:
            return self.latest_criterion
        return None

    @property
    def earliest_score(self) -> float | None:
        if self.earliest_criterion is not None:
            return self.earliest_criterion
        return None

    @property
    def min_score(self) -> float | None:
        if not self._queue_is_empty():
            return min(self.score_history)
        return None

    @property
    def max_score(self) -> float | None:
        if not self._queue_is_empty():
            return max(self.score_history)
        return None

    @abstractmethod
    def stopping_condition_met(self) -> bool: ...
