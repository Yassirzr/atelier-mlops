# Atelier Pratique MLOps — Git + DVC + MLflow

Projet réalisé par **Yassir Zerrouk** (EMSI Tanger — Module `DEVIA_MLOPS`, encadré par **Dr. Ing. Bakkali Yedri Othman**).

## Structure du dépôt

```text
atelier-mlops/
├── .dvc/                         # Configuration DVC (remote local)
├── .github/workflows/mlops.yml   # Workflow GitHub Actions
├── data/raw/
│   ├── iris.csv.dvc              # Métadonnées DVC du dataset Iris (150 lignes)
│   └── wine.csv.dvc              # Métadonnées DVC du dataset Wine (178 lignes)
├── src/
│   ├── prepare_data.py           # Génération de data/raw/iris.csv
│   ├── prepare_wine.py           # Génération de data/raw/wine.csv
│   ├── train.py                  # Entraînement Random Forest + tracking MLflow
│   └── train_knn.py              # Comparaison KNN (k=3, 5, 7) dans MLflow
├── reports/
│   ├── metrics.json              # Métriques du pipeline DVC
│   ├── Compte_Rendu_Atelier_MLOps_Git_DVC_MLflow_Yassir_Zerrouk.pdf
│   └── Compte_Rendu_Atelier_MLOps_Git_DVC_MLflow_Yassir_Zerrouk.docx
├── params.yaml                   # Hyperparamètres du pipeline
├── dvc.yaml                      # Définition du pipeline DVC
├── dvc.lock                      # Empreintes MD5 verrouillées
└── requirements.txt
```

## Installation et reproduction

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Générer ou récupérer les données puis reproduire le pipeline :
python src/prepare_data.py
python src/prepare_wine.py
dvc repro
dvc metrics show

# Lancer les runs KNN et ouvrir MLflow UI :
python src/train_knn.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Tags Git

- `v1.0` : Random Forest (`n_estimators=100`, `max_depth=5`) — `accuracy = 0.9333`
- `v2.0` : Random Forest (`n_estimators=200`, `max_depth=8`) — `accuracy = 0.9000`
