import pandas as pd
from artifact_torch.multiclass_classification import (
    ClassSpec,
    MulticlassClassificationRoutineData,
    MulticlassClassStore,
)
from artifact_torch.nn import DataLoader

from demos.multiclass_classification.config import BATCH_SIZE, LS_FEATURES
from demos.multiclass_classification.dataset import PatientDataset
from demos.multiclass_classification.model import MLPInput


class DemoDataUtils:
    @staticmethod
    def build_data_loader(df: pd.DataFrame, class_spec: ClassSpec) -> DataLoader[MLPInput]:
        dataset = PatientDataset(df=df, class_spec=class_spec)
        return DataLoader(dataset=dataset, batch_size=BATCH_SIZE, shuffle=True)

    @staticmethod
    def build_artifact_routine_data(
        df: pd.DataFrame, class_spec: ClassSpec
    ) -> MulticlassClassificationRoutineData[pd.DataFrame]:
        return MulticlassClassificationRoutineData(
            true_class_store=MulticlassClassStore.from_class_names_and_spec(
                class_spec=class_spec, id_to_class=df[class_spec.label_name].to_dict()
            ),
            classification_data=df[LS_FEATURES],
        )
