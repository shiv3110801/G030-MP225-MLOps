# G030 / MP225 — Household Electricity Use in Guwahati

SCSE3040 MLOps mini project, batch 70. The service predicts a household's monthly electricity use in kWh from eight inputs available by mid-month. Model error is measured with mean absolute error (MAE) in kWh.

| Member | Enrolment |
| --- | --- |
| Agnishwar Mukherjee | S24CSEU2616 |
| Shivnandan Upadhyay | S24CSEU2727 |
| Shourya Singh | S24CSEU2627 |
| Jackiv Garg | S24CSEU2618 |

## Install and inspect the inputs

Use Python 3.12 in a virtual environment. Run commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

Copy the original `train.csv` and `later.csv` from your G030 assignment packet into `data/raw/`. Git stores their DVC pointers. The holdout feature CSV is already in Git. This project has no shared DVC remote. To populate your local DVC cache, run `dvc add data/raw/train.csv data/raw/later.csv` and confirm the pointers stay unchanged.

```sh
python -m src.mp225.audit
```

The audit shows the seven data checks. The original training data contains post-reading billed units, the AC placeholder `9999`, and a period of stuck room counts. The model excludes billed units. The cleaner masks the two bad readings, and the pipeline fits replacement medians on its training data.

## Train, compare and export

```sh
python -m src.mp225.train
```

The command creates a new SQLite MLflow database. For a rerun after cloning, use `python -m src.mp225.train --database mlflow-local.db` with an unused database filename. A rerun refreshes the findings, champion export, and prediction CSV locally. Model artifacts for the new registry live in the local MLflow artifact directory. The committed database records the original runs and the committed joblib file runs the API.

The pipeline tries three Ridge settings on a chronological January–June split. It fits the best setting on all cleaned January–June data to get v1. It then checks the six numeric inputs for drift, computes v1 MAE for each feeder, and trains v2 on the same cleaned training data plus the first 210 July–August records in date order. The last 90 later records are the common comparison set. The model changes only when v2 lowers MAE by at least 8%.

`reports/findings.yaml` records the result. `models/model.joblib` is the MLflow champion used by the API and by the 250 predictions in `predictions/holdout_predictions.csv`.

## Run the service

```sh
docker build -t mp225-api:1.0 .
docker run --rm -p 8000:8000 mp225-api:1.0
```

Open `http://localhost:8000/docs` to try `POST /predict`. A response contains `prediction` in kWh. `GET /health` reports status. The API rejects AC hours below zero, solar capacity above 8.5 kW, and extra fields. A prediction produces one JSON log line on stdout. The manifests in `k8s/` define three replicas and a service on port 80.

## Run the Streamlit frontend

From the repository root, install the dependencies and start the API:

```sh
python -m pip install -r requirements.txt -r requirements-ui.txt
python -m uvicorn app.main:app --port 8000
```

In a second terminal with the same environment, run:

```sh
python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`. Edit the household details and select **Estimate electricity use**. The page calls the FastAPI service and displays its estimate in kWh. If the API is running at a different address, set `MP225_API_URL` to its base URL before starting Streamlit.

For example, if you start Uvicorn on port 8766, run `$env:MP225_API_URL = 'http://127.0.0.1:8766'` in your Streamlit terminal on PowerShell.

The DVC and API handoff commits keep their original authors. Codex assisted with implementation and verification of the integration work.
