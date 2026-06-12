from datetime import datetime
import os
import sys
from pathlib import Path
from airflow import DAG
from airflow.operators.python import PythonOperator
from mlflow.tracking import MlflowClient

RETRAIN_MODULE_PATH = Path("/opt/airflow/project")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "arbre-prediction-retrain"

client = MlflowClient(tracking_uri=MLFLOW_URI)


def run_retrain():
    print("🚀 lancement retrain()")
    sys.path.insert(0, str(RETRAIN_MODULE_PATH))
    from retrain import retrain  
    retrain()
    return "success"


def check_new_run_in_mlflow():
    print("🔍 check MLflow")

    experiments = client.search_experiments(
        filter_string=f"name = '{EXPERIMENT_NAME}'"
    )

    if not experiments:
        print("❌ experiment introuvable")
        return "no_experiment"

    exp = experiments[0]

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )

    if not runs:
        print("❌ aucun run")
        return "no_run"

    run = runs[0]

    print(f"✅ run_id: {run.info.run_id}")
    print(f"📊 r2: {run.data.metrics.get('r2')}")

    return "run_found"


with DAG(
    dag_id="dag_retrain",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlops", "retrain"],
) as dag:

    task1 = PythonOperator(
        task_id="run_retrain",
        python_callable=run_retrain,
    )

    task2 = PythonOperator(
        task_id="check_mlflow",
        python_callable=check_new_run_in_mlflow,
    )

    task1 >> task2