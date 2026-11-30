import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_PATH = ROOT / os.environ["DATA_PATH"]
TEST_SIZE = float(os.environ["TEST_SIZE"])
RANDOM_SEED = int(os.environ["RANDOM_SEED"])
TARGET_COLUMN = os.environ["TARGET_COLUMN"]


def load_data(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Brak pliku z danymi: {path}")
    return pd.read_csv(path)


def split_data(df, test_size, seed, target=TARGET_COLUMN):
    if df.empty:
        raise ValueError("Zbiór danych jest pusty")
    if target not in df.columns:
        raise ValueError(f"Brak kolumny docelowej '{target}'")
    if not 0 < test_size < 1:
        raise ValueError("test_size musi być z przedziału (0, 1)")
    X = df.drop(columns=target)
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def export_dataset(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    load_wine(as_frame=True).frame.to_csv(path, index=False)


if __name__ == "__main__":
    if not DATA_PATH.exists():
        export_dataset(DATA_PATH)
        print(f"Zapisano zbiór wine do {DATA_PATH}")
    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(df, TEST_SIZE, RANDOM_SEED)
    print(f"[data_prep] Wczytano {len(df)} próbek, {df.shape[1] - 1} cech")
    print(f"[data_prep] Podział: {len(X_train)} treningowych, {len(X_test)} testowych")
