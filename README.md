# Titanic ML Pipeline — Airflow + MLflow

## Project Structure
```
titanic_pipeline/
├── docker-compose.yaml       ← All services (Airflow + MLflow + Postgres)
├── .env                      ← Hyperparameter configuration
├── dags/
│   └── titanic_pipeline.py   ← Main DAG (all 10 tasks)
├── data/
│   └── Titanic-Dataset.csv   ← Place dataset here
├── logs/                     ← Airflow logs (auto-created)
├── plugins/                  ← Airflow plugins (empty)
└── mlruns/                   ← MLflow experiment tracking
```

---

## Setup & Run Instructions

### Step 1 — Start all services
Open PowerShell in `D:\titanic_pipeline` and run:
```powershell
docker compose up -d
```
Wait ~2 minutes for all containers to initialize.

### Step 2 — Access the UIs
| Service  | URL                    | Username | Password |
|----------|------------------------|----------|----------|
| Airflow  | http://localhost:8080  | admin    | admin    |
| MLflow   | http://localhost:5000  | —        | —        |

### Step 3 — Run the DAG (Task 10: Run 3 times)
In Airflow UI:
1. Find `titanic_ml_pipeline` DAG
2. Click the ▶️ **Trigger DAG** button
3. For different runs, edit `.env` file with different hyperparameters before triggering

#### Run 1 (default .env)
```
MODEL_TYPE=RandomForest
N_ESTIMATORS=100
MAX_DEPTH=5
```

#### Run 2 (edit .env, then restart + trigger)
```
MODEL_TYPE=RandomForest
N_ESTIMATORS=200
MAX_DEPTH=10
```

#### Run 3 (edit .env, then restart + trigger)
```
MODEL_TYPE=LogisticRegression
MAX_ITER=300
```
After editing `.env`, restart the scheduler:
```powershell
docker compose restart airflow-scheduler
```

---

## Task Dependencies Explanation

```
data_ingestion
      │
data_validation          ← Retries 2x if validation fails
      │
 ┌────┴────┐
 │         │             ← PARALLEL execution
handle_   feature_
missing   engineering
 └────┬────┘
      │
data_encoding            ← Waits for both parallel tasks
      │
model_training           ← Logs to MLflow
      │
model_evaluation         ← Logs metrics to MLflow
      │
branch_accuracy          ← BranchPythonOperator
 ┌────┴────┐
 │         │             ← BRANCHING (only one path runs)
register  reject
model     model
 └────┬────┘
      │
     end
```

**No cyclic dependencies** — all edges flow strictly downward.

---

## Stop Services
```powershell
docker compose down
```
To also delete all data:
```powershell
docker compose down -v
```
