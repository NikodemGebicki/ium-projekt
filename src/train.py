import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import load_data, split_data

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_PATH = ROOT / os.environ["DATA_PATH"]
MODEL_PATH = ROOT / os.environ["MODEL_PATH"]
TEST_SIZE = float(os.environ["TEST_SIZE"])
RANDOM_SEED = int(os.environ["RANDOM_SEED"])
LOGREG_C = float(os.environ["LOGREG_C"])
LOGREG_MAX_ITER = int(os.environ["LOGREG_MAX_ITER"])


def build_model(c, max_iter, seed):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=c, max_iter=max_iter, random_state=seed)),
    ])


def train(df):
    X_train, _, y_train, _ = split_data(df, TEST_SIZE, RANDOM_SEED)
    model = build_model(LOGREG_C, LOGREG_MAX_ITER, RANDOM_SEED)
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    model = train(load_data(DATA_PATH))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"[train] Wytrenowano {model.named_steps['clf']}")
    print(f"[train] Zapisano model do {MODEL_PATH}")
