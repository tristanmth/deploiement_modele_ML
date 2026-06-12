from datetime import datetime
from pathlib import Path
import json
import pandas as pd

from airflow import DAG
from airflow.operators.python import PythonOperator

BASE_DIR = Path(__file__).resolve().parents[1]
HELP_DATA_DIR = BASE_DIR / "help_data"
OUTPUT_FILE = BASE_DIR / "data" / "retrain_dataset.csv"

EXPECTED_FIELDS = {
    "genre_bota",
    "espece",
    "stadededeveloppement",
    "hauteurarbre",
    "typenature",
    "latitude",
    "longitude",
    "anneedeplantation",
}

def load_and_validate(**context):
    valid_rows = []
    invalid_files = []
    json_files = list(HELP_DATA_DIR.glob("*.json"))

    if not json_files:
        print(f"Aucun fichier JSON trouvé dans {HELP_DATA_DIR}")
        return {"valid_rows": [], "invalid_files": []}

    for file_path in json_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not EXPECTED_FIELDS.issubset(data.keys()):
                invalid_files.append(file_path.name)
                continue

            if data["genre_bota"] is None or data["espece"] is None:
                invalid_files.append(file_path.name)
                continue

            if data["latitude"] is None or data["longitude"] is None:
                invalid_files.append(file_path.name)
                continue

            valid_rows.append(data)

        except Exception as e:
            print(f"Fichier invalide {file_path.name}: {e}")
            invalid_files.append(file_path.name)

    print(f"Fichiers valides: {len(valid_rows)}")
    print(f"Fichiers invalides: {len(invalid_files)}")

    return {"valid_rows": valid_rows, "invalid_files": invalid_files}

def prepare_dataset(ti, **context):
    result = ti.xcom_pull(task_ids="load_and_validate")
    valid_rows = result["valid_rows"]

    if not valid_rows:
        print("Aucune donnée valide à préparer.")
        return str(OUTPUT_FILE)

    df = pd.DataFrame(valid_rows)

    for col in ["genre_bota", "espece", "stadededeveloppement", "typenature"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Dataset sauvegardé dans {OUTPUT_FILE}")
    return str(OUTPUT_FILE)

with DAG(
    dag_id="dag_preprocessing",
    start_date=datetime(2025, 1, 1),
    schedule_interval=None,
    catchup=False,
    tags=["mlops", "preprocessing"],
) as dag:

    task_load_and_validate = PythonOperator(
        task_id="load_and_validate",
        python_callable=load_and_validate,
    )

    task_prepare_dataset = PythonOperator(
        task_id="prepare_dataset",
        python_callable=prepare_dataset,
    )

    task_load_and_validate >> task_prepare_dataset