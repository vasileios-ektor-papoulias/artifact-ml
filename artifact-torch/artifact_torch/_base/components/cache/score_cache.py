import numpy as np
import pandas as pd

from artifact_torch._base.components.cache.cache import AlignedCache


class ScoreCache(AlignedCache[float]):
    def __init__(self):
        super().__init__()
        self._df_scores: pd.DataFrame = self._build_df(cache=self._cache, n_entries=self.n_entries)

    @property
    def scores(self) -> pd.DataFrame:
        return self._df_scores

    def clear(self) -> None:
        super().clear()
        self._df_scores = self._build_df(cache=self._cache, n_entries=self.n_entries)

    def append(self, items: dict[str, float]) -> None:
        super().append(items=items)
        self._df_scores = self._build_df(cache=self._cache, n_entries=self.n_entries)

    def get_latest_non_null(self, key: str) -> float | None:
        if key in self._df_scores.columns:
            series = self._df_scores[key].dropna()
            if not series.empty:
                return float(series.iloc[-1])
        return None

    @staticmethod
    def _build_df(cache: dict[str, list[float | None]], n_entries: int) -> pd.DataFrame:
        sanitized: dict[str, list[float]] = {
            k: [np.nan if v_item is None else v_item for v_item in v_list]
            for k, v_list in cache.items()
        }
        df = pd.DataFrame(sanitized, index=range(n_entries)).astype(pd.SparseDtype("float"))
        return df
