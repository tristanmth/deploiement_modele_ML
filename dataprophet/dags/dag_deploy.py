from datetime import datetime
import os

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from mlflow.tracking import MlflowClient

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

EXPERIMENT_NAME = "arbre-prediction-retrain"
MODEL_NAME = "DataProphet"
MIN_IMPROVEMENT = 0.01  # +1 %

client = MlflowClient(tracking_uri=MLFLOW_URI)


def evaluate_metrics():
    print("🔍 Comparaison nouveau modèle vs Production")

    experiments = client.search_experiments(
        filter_string=f"name = '{EXPERIMENT_NAME}'"
    )

    if not experiments:
        return "skip_promotion"

    exp = experiments[0]

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )

    if not runs:
        return "skip_promotion"

    latest_run = runs[0]
    new_r2 = latest_run.data.metrics.get("r2")

    prod_versions = client.get_latest_versions(
        MODEL_NAME,
        stages=["Production"]
    )

    # Aucun modèle en production → on promeut
    if not prod_versions:
        print("✅ Pas de modèle en Production")
        return "promote_to_production"

    prod_run = client.get_run(prod_versions[0].run_id)
    prod_r2 = prod_run.data.metrics.get("r2")

    print(f"Production R² : {prod_r2}")
    print(f"Nouveau R² : {new_r2}")

    if new_r2 > prod_r2 + MIN_IMPROVEMENT:
        return "promote_to_production"

    return "skip_promotion"


def promote_to_production():
    print("🚀 Promotion du modèle Staging")

    staging_versions = client.get_latest_versions(
        MODEL_NAME,
        stages=["Staging"]
    )

    if not staging_versions:
        print("❌ Aucun modèle en Staging")
        return

    version = staging_versions[0].version

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )

    print(f"✅ Version {version} promue en Production")


def skip_promotion():
    print("⏸️ Modèle non promu")


with DAG(
    dag_id="dag_deploy",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlops", "deploy"],
) as dag:

    evaluate_task = BranchPythonOperator(
        task_id="evaluate_metrics",
        python_callable=evaluate_metrics,
    )

    promote_task = PythonOperator(
        task_id="promote_to_production",
        python_callable=promote_to_production,
    )

    skip_task = PythonOperator(
        task_id="skip_promotion",
        python_callable=skip_promotion,
    )

    evaluate_task >> [promote_task, skip_task]