import os
import yaml
import json
import joblib
import mlflow
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

with open("params.yaml", "r", encoding="utf-8") as file:
    params = yaml.safe_load(file)["train"]

df = pd.read_csv("data/raw/iris.csv")
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["test_size"],
    random_state=params["random_state"],
    stratify=y,
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("TP_Iris_Classification")

run_name = f"RandomForest_Iris_{params['n_estimators']}trees_d{params['max_depth']}"
with mlflow.start_run(run_name=run_name):
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        random_state=params["random_state"],
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(
            float(precision_score(y_test, predictions, average="weighted")), 4
        ),
        "recall": round(
            float(recall_score(y_test, predictions, average="weighted")), 4
        ),
        "f1_score": round(
            float(f1_score(y_test, predictions, average="weighted")), 4
        ),
    }

    mlflow.log_params({"model_type": "RandomForest", **params})
    mlflow.log_metrics(metrics)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")
    mlflow.log_artifact("models/model.pkl", artifact_path="model")

    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print(f"[{run_name}] Métriques :", metrics)
    print("Modèle entraîné et enregistré.")
