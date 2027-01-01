import pandas as pd
from artifact_torch.nn import DataLoader
from artifact_torch.regression import RegressionRoutineData, TargetSpec, TargetStore

from demos.regression.config import BATCH_SIZE, LS_FEATURES
from demos.regression.dataset import PatientDataset
from demos.regression.model import MLPInput


class DemoDataUtils:
    @staticmethod
    def build_data_loader(df: pd.DataFrame) -> DataLoader[MLPInput]:
        dataset = PatientDataset(df=df)
        return DataLoader(dataset=dataset, batch_size=BATCH_SIZE, shuffle=True)

    @staticmethod
    def build_artifact_routine_data(
        df: pd.DataFrame, target_spec: TargetSpec
    ) -> RegressionRoutineData[pd.DataFrame]:
        return RegressionRoutineData(
            true_store=TargetStore(
                target_spec=target_spec, id_to_value=df[target_spec.target_name].to_dict()
            ),
            regression_data=df[LS_FEATURES],
        )
