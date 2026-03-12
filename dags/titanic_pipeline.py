"""
Titanic ML Pipeline DAG
=======================
End-to-end ML pipeline using Apache Airflow + MLflow.
Covers all 10 tasks: ingestion, validation, parallel processing,
encoding, training, evaluation, branching, registration.
"""

from datetime import datetime, timedelta
import os
import json

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

# ── Hyperparameters (change these between runs for Task 10) ──────────────────
# Run 1: MODEL_TYPE="LogisticRegression", MAX_ITER=100,  N_ESTIMATORS=100, MAX_DEPTH=5
# Run 2: MODEL_TYPE="RandomForest",       MAX_ITER=200,  N_ESTIMATORS=200, MAX_DEPTH=10
# Run 3: MODEL_TYPE="RandomForest",       MAX_ITER=300,  N_ESTIMATORS=50,  MAX_DEPTH=3
MODEL_TYPE    = os.getenv("MODEL_TYPE",    "RandomForest")
MAX_ITER      = int(os.getenv("MAX_ITER",  "100"))
N_ESTIMATORS  = int(os.getenv("N_ESTIMATORS", "100"))
MAX_DEPTH     = int(os.getenv("MAX_DEPTH", "5"))
ACCURACY_THRESHOLD = 0.80

DATA_PATH = "/opt/airflow/data/Titanic-Dataset.csv"
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "Titanic_Survival_Prediction"

# ── Default DAG arguments ────────────────────────────────────────────────────
default_args = {
    "owner": "student",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(seconds=10),
}

# ════════════════════════════════════════════════════════════════════════════
# TASK 2 — Data Ingestion
# ════════════════════════════════════════════════════════════════════════════
def task_data_ingestion(**context):
    import pandas as pd

    print(f"[Ingestion] Loading dataset from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    print(f"[Ingestion] Dataset shape: {df.shape}")
    print(f"[Ingestion] Columns: {list(df.columns)}")

    missing = df.isnull().sum()
    missing_counts = missing[missing > 0].to_dict()
    print(f"[Ingestion] Missing values:\n{missing_counts}")

    # Push dataset path and shape via XCom
    context["ti"].xcom_push(key="data_path",      value=DATA_PATH)
    context["ti"].xcom_push(key="dataset_shape",  value=list(df.shape))
    context["ti"].xcom_push(key="missing_counts", value=missing_counts)

    print("[Ingestion] ✅ Data ingestion complete.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 3 — Data Validation
# ════════════════════════════════════════════════════════════════════════════
def task_data_validation(**context):
    import pandas as pd

    data_path = context["ti"].xcom_pull(key="data_path", task_ids="data_ingestion")
    df = pd.read_csv(data_path)

    total = len(df)
    age_missing_pct      = df["Age"].isnull().sum()      / total * 100
    embarked_missing_pct = df["Embarked"].isnull().sum() / total * 100

    print(f"[Validation] Age missing:      {age_missing_pct:.2f}%")
    print(f"[Validation] Embarked missing: {embarked_missing_pct:.2f}%")

    # Raise exception if missing > 30% (demonstrates retry behavior)
    if age_missing_pct > 30:
        raise ValueError(
            f"[Validation] ❌ Age missing {age_missing_pct:.1f}% > 30% threshold!"
        )
    if embarked_missing_pct > 30:
        raise ValueError(
            f"[Validation] ❌ Embarked missing {embarked_missing_pct:.1f}% > 30% threshold!"
        )

    print("[Validation] ✅ All columns within acceptable missing-value limits.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 4a — Handle Missing Values  (parallel with 4b)
# ════════════════════════════════════════════════════════════════════════════
def task_handle_missing(**context):
    import pandas as pd

    data_path = context["ti"].xcom_pull(key="data_path", task_ids="data_ingestion")
    df = pd.read_csv(data_path)

    # Fill Age with median, Embarked with mode
    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
    df["Fare"].fillna(df["Fare"].median(), inplace=True)

    print(f"[Missing] Age nulls remaining:      {df['Age'].isnull().sum()}")
    print(f"[Missing] Embarked nulls remaining: {df['Embarked'].isnull().sum()}")

    out_path = "/opt/airflow/data/titanic_missing_handled.csv"
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="missing_handled_path", value=out_path)
    print("[Missing] ✅ Missing values handled.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 4b — Feature Engineering  (parallel with 4a)
# ════════════════════════════════════════════════════════════════════════════
def task_feature_engineering(**context):
    import pandas as pd

    data_path = context["ti"].xcom_pull(key="data_path", task_ids="data_ingestion")
    df = pd.read_csv(data_path)

    # FamilySize and IsAlone
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)

    print(f"[Features] FamilySize stats:\n{df['FamilySize'].describe()}")
    print(f"[Features] IsAlone distribution:\n{df['IsAlone'].value_counts().to_dict()}")

    out_path = "/opt/airflow/data/titanic_features.csv"
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="features_path", value=out_path)
    print("[Features] ✅ Feature engineering complete.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 5 — Data Encoding
# ════════════════════════════════════════════════════════════════════════════
def task_data_encoding(**context):
    import pandas as pd

    missing_path  = context["ti"].xcom_pull(key="missing_handled_path", task_ids="handle_missing")
    features_path = context["ti"].xcom_pull(key="features_path",        task_ids="feature_engineering")

    df_missing  = pd.read_csv(missing_path)
    df_features = pd.read_csv(features_path)

    # Merge the two parallel outputs on index
    df = df_missing.copy()
    df["FamilySize"] = df_features["FamilySize"]
    df["IsAlone"]    = df_features["IsAlone"]

    # Encode Sex: male=1, female=0
    df["Sex"] = df["Sex"].map({"male": 1, "female": 0})

    # Encode Embarked: S=0, C=1, Q=2
    embarked_map = {"S": 0, "C": 1, "Q": 2}
    df["Embarked"] = df["Embarked"].map(embarked_map)

    # Drop irrelevant columns
    drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    print(f"[Encoding] Final columns: {list(df.columns)}")
    print(f"[Encoding] Shape after encoding: {df.shape}")
    print(f"[Encoding] Sample:\n{df.head(3)}")

    out_path = "/opt/airflow/data/titanic_encoded.csv"
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="encoded_path", value=out_path)
    print("[Encoding] ✅ Encoding complete.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 6 — Model Training with MLflow
# ════════════════════════════════════════════════════════════════════════════
def task_model_training(**context):
    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from sklearn.linear_model  import LogisticRegression
    from sklearn.ensemble      import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    encoded_path = context["ti"].xcom_pull(key="encoded_path", task_ids="data_encoding")
    df = pd.read_csv(encoded_path)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"[Training] MLflow Run ID: {run_id}")

        # Log hyperparameters
        mlflow.log_param("model_type",   MODEL_TYPE)
        mlflow.log_param("max_iter",     MAX_ITER)
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("max_depth",    MAX_DEPTH)
        mlflow.log_param("train_size",   len(X_train))
        mlflow.log_param("test_size",    len(X_test))

        # Train model
        if MODEL_TYPE == "LogisticRegression":
            model = LogisticRegression(max_iter=MAX_ITER, random_state=42)
        else:
            model = RandomForestClassifier(
                n_estimators=N_ESTIMATORS,
                max_depth=MAX_DEPTH,
                random_state=42
            )

        model.fit(X_train, y_train)
        print(f"[Training] ✅ {MODEL_TYPE} trained successfully.")

        # Log model artifact
        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_param("dataset_size", len(df))

        # Save test data for evaluation
        test_data_path = "/opt/airflow/data/X_test.csv"
        test_label_path = "/opt/airflow/data/y_test.csv"
        X_test.to_csv(test_data_path, index=False)
        y_test.to_csv(test_label_path, index=False)

    context["ti"].xcom_push(key="run_id",          value=run_id)
    context["ti"].xcom_push(key="test_data_path",  value=test_data_path)
    context["ti"].xcom_push(key="test_label_path", value=test_label_path)
    print("[Training] ✅ Model training and MLflow logging complete.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 7 — Model Evaluation
# ════════════════════════════════════════════════════════════════════════════
def task_model_evaluation(**context):
    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score
    )

    run_id          = context["ti"].xcom_pull(key="run_id",          task_ids="model_training")
    test_data_path  = context["ti"].xcom_pull(key="test_data_path",  task_ids="model_training")
    test_label_path = context["ti"].xcom_pull(key="test_label_path", task_ids="model_training")

    X_test = pd.read_csv(test_data_path)
    y_test = pd.read_csv(test_label_path).squeeze()

    mlflow.set_tracking_uri(MLFLOW_URI)

    # Load the trained model from the run
    model_uri = f"runs:/{run_id}/model"
    model     = mlflow.sklearn.load_model(model_uri)
    y_pred    = model.predict(X_test)

    # Compute metrics
    accuracy  = accuracy_score(y_test,  y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test,    y_pred, zero_division=0)
    f1        = f1_score(y_test,        y_pred, zero_division=0)

    print(f"[Evaluation] Accuracy:  {accuracy:.4f}")
    print(f"[Evaluation] Precision: {precision:.4f}")
    print(f"[Evaluation] Recall:    {recall:.4f}")
    print(f"[Evaluation] F1-Score:  {f1:.4f}")

    # Log all metrics to MLflow
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy",  accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall",    recall)
        mlflow.log_metric("f1_score",  f1)

    # Push accuracy via XCom for branching
    context["ti"].xcom_push(key="accuracy", value=float(accuracy))
    context["ti"].xcom_push(key="run_id",   value=run_id)
    print("[Evaluation] ✅ Metrics logged to MLflow.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 8 — Branching Logic
# ════════════════════════════════════════════════════════════════════════════
def task_branch_on_accuracy(**context):
    accuracy = context["ti"].xcom_pull(key="accuracy", task_ids="model_evaluation")
    print(f"[Branch] Accuracy = {accuracy:.4f}, Threshold = {ACCURACY_THRESHOLD}")

    if accuracy >= ACCURACY_THRESHOLD:
        print("[Branch] ✅ Accuracy meets threshold → register_model")
        return "register_model"
    else:
        print("[Branch] ❌ Accuracy below threshold → reject_model")
        return "reject_model"


# ════════════════════════════════════════════════════════════════════════════
# TASK 9a — Model Registration
# ════════════════════════════════════════════════════════════════════════════
def task_register_model(**context):
    import mlflow
    from mlflow.tracking import MlflowClient

    run_id = context["ti"].xcom_pull(key="run_id", task_ids="model_evaluation")
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()

    model_name = "TitanicSurvivalModel"
    model_uri  = f"runs:/{run_id}/model"

    # Register model in MLflow Model Registry
    result = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = result.version

    print(f"[Register] ✅ Model registered: {model_name} v{version}")
    print(f"[Register] Run ID: {run_id}")

    # Tag the version
    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="status",
        value="approved"
    )
    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="model_type",
        value=MODEL_TYPE
    )
    print(f"[Register] ✅ Model tagged as approved in registry.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 9b — Model Rejection
# ════════════════════════════════════════════════════════════════════════════
def task_reject_model(**context):
    import mlflow

    run_id   = context["ti"].xcom_pull(key="run_id",   task_ids="model_evaluation")
    accuracy = context["ti"].xcom_pull(key="accuracy", task_ids="model_evaluation")

    mlflow.set_tracking_uri(MLFLOW_URI)

    rejection_reason = (
        f"Model rejected: accuracy {accuracy:.4f} "
        f"is below threshold {ACCURACY_THRESHOLD}. "
        f"Model type: {MODEL_TYPE}."
    )
    print(f"[Reject] ❌ {rejection_reason}")

    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("status",           "rejected")
        mlflow.set_tag("rejection_reason", rejection_reason)

    print("[Reject] Rejection reason logged to MLflow.")


# ════════════════════════════════════════════════════════════════════════════
# DAG DEFINITION
# ════════════════════════════════════════════════════════════════════════════
with DAG(
    dag_id="titanic_ml_pipeline",
    default_args=default_args,
    description="Titanic survival prediction pipeline with Airflow + MLflow",
    schedule_interval=None,          # Trigger manually
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["titanic", "mlflow", "classification"],
) as dag:

    # ── Task 2: Data Ingestion ───────────────────────────────────────────────
    data_ingestion = PythonOperator(
        task_id="data_ingestion",
        python_callable=task_data_ingestion,
    )

    # ── Task 3: Data Validation (with retry) ────────────────────────────────
    data_validation = PythonOperator(
        task_id="data_validation",
        python_callable=task_data_validation,
        retries=2,
        retry_delay=timedelta(seconds=5),
    )

    # ── Task 4a: Handle Missing Values (parallel) ───────────────────────────
    handle_missing = PythonOperator(
        task_id="handle_missing",
        python_callable=task_handle_missing,
    )

    # ── Task 4b: Feature Engineering (parallel) ─────────────────────────────
    feature_engineering = PythonOperator(
        task_id="feature_engineering",
        python_callable=task_feature_engineering,
    )

    # ── Task 5: Data Encoding ───────────────────────────────────────────────
    data_encoding = PythonOperator(
        task_id="data_encoding",
        python_callable=task_data_encoding,
    )

    # ── Task 6: Model Training ──────────────────────────────────────────────
    model_training = PythonOperator(
        task_id="model_training",
        python_callable=task_model_training,
    )

    # ── Task 7: Model Evaluation ────────────────────────────────────────────
    model_evaluation = PythonOperator(
        task_id="model_evaluation",
        python_callable=task_model_evaluation,
    )

    # ── Task 8: Branch on Accuracy ──────────────────────────────────────────
    branch_accuracy = BranchPythonOperator(
        task_id="branch_accuracy",
        python_callable=task_branch_on_accuracy,
    )

    # ── Task 9a: Register Model ─────────────────────────────────────────────
    register_model = PythonOperator(
        task_id="register_model",
        python_callable=task_register_model,
    )

    # ── Task 9b: Reject Model ───────────────────────────────────────────────
    reject_model = PythonOperator(
        task_id="reject_model",
        python_callable=task_reject_model,
    )

    # ── End ─────────────────────────────────────────────────────────────────
    end = EmptyOperator(
        task_id="end",
        trigger_rule="none_failed_min_one_success",
    )

    # ════════════════════════════════════════════════════════════════════════
    # TASK DEPENDENCIES
    # ════════════════════════════════════════════════════════════════════════
    #
    #  data_ingestion
    #       │
    #  data_validation
    #       │
    #  ┌────┴────┐
    #  │         │    ← PARALLEL
    #  handle    feature
    #  missing   engineering
    #  └────┬────┘
    #       │
    #  data_encoding
    #       │
    #  model_training
    #       │
    #  model_evaluation
    #       │
    #  branch_accuracy
    #  ┌────┴────┐
    #  │         │    ← BRANCHING
    #  register  reject
    #  model     model
    #  └────┬────┘
    #       │
    #      end
    #
    data_ingestion >> data_validation
    data_validation >> [handle_missing, feature_engineering]
    [handle_missing, feature_engineering] >> data_encoding
    data_encoding >> model_training >> model_evaluation
    model_evaluation >> branch_accuracy
    branch_accuracy >> [register_model, reject_model]
    [register_model, reject_model] >> end
