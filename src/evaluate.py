import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import load_data, split_data

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_PATH = ROOT / os.environ["DATA_PATH"]
MODEL_PATH = ROOT / os.environ["MODEL_PATH"]
RESULTS_PATH = ROOT / os.environ["RESULTS_PATH"]
TEST_SIZE = float(os.environ["TEST_SIZE"])
RANDOM_SEED = int(os.environ["RANDOM_SEED"])


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return accuracy_score(y_test, y_pred), classification_report(y_test, y_pred, digits=3)


if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    _, X_test, _, y_test = split_data(load_data(DATA_PATH), TEST_SIZE, RANDOM_SEED)
    acc, report = evaluate(model, X_test, y_test)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write(f"Model: {MODEL_PATH.name}\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)

    print(f"[evaluate] Accuracy na zbiorze testowym: {acc:.4f}")
    print(report)
    print(f"[evaluate] Zapisano wyniki do {RESULTS_PATH}")
