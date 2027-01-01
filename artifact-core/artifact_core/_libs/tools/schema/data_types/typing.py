import datetime

import numpy as np
import pandas as pd

TabularDataDType = (
    type[int]
    | type[float]
    | type[str]
    | type[bool]
    | type[object]
    | type[np.generic]
    | type[np.dtype]
    | type[pd.api.extensions.ExtensionDtype]
    | type[datetime.date]
    | type[datetime.datetime]
    | type[pd.Timestamp]
    | type[pd.DatetimeIndex]
    | type[pd.Timedelta]
    | type[pd.TimedeltaIndex]
)
