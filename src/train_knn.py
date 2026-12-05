import os
import tempfile
import yaml
import joblib
import mlflow
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

with open("params.yaml", "r", encoding="utf-8") as file:
    cfg = yaml.safe_load(file)
    train_params = cfg["train"]
    knn_params = cfg["knn"]

df = pd.read_csv("data/raw/iris.csv")
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=train_params["test_size"],
    random_state=train_params["random_state"],
    stratify=y,
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("TP_Iris_Classification")

for k in knn_params["n_neighbors_list"]:
    run_name = f"KNN_Iris_k{k}"
    with mlflow.start_run(run_name=run_name):
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=k, weights=knn_params["weights"])),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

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

        mlflow.log_params({
            "model_type": "KNN",
            "n_neighbors": k,
            "weights": knn_params["weights"],
            "test_size": train_params["test_size"],
            "random_state": train_params["random_state"],
        })
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, f"knn_model_k{k}.pkl")
            joblib.dump(pipeline, model_path)
            mlflow.log_artifact(model_path, artifact_path="model")

        print(f"[{run_name}] Métriques :", metrics)
