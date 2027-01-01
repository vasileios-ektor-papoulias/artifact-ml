from pathlib import Path

import torch

DATASET_PATH = Path(__file__).resolve().parents[2] / "assets" / "real.csv"
LS_FEATURES = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak", "HeartDisease"]
LABEL = "ChestPainType"
LS_CLASS_NAMES = ["ASY", "ATA", "NAP", "TA"]
VALIDATION_SHARE = 0.2

LS_HIDDEN_SIZES = [64, 32]
DEVICE = torch.device("cpu")
N_EPOCHS = 30
LEARNING_RATE = 0.001
BATCH_SIZE = 64
VALIDATION_PERIOD = 5

EXPERIMENT_ID = "multiclass_demo"
