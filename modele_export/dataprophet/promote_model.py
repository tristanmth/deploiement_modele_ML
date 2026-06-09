import mlflow
from mlflow.tracking import MlflowClient

# Config
MLFLOW_URI = "http://localhost:5000"
MODEL_NAME = "DataProphet"

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()

# -----------------------------
# LISTER toutes les versions
# -----------------------------
print(f"\n📋 Versions du modèle '{MODEL_NAME}' :\n")
versions = client.search_model_versions(f"name='{MODEL_NAME}'")

for v in versions:
    print(f"  Version {v.version} | Stage: {v.current_stage} | Run: {v.run_id[:8]}... | Status: {v.status}")

# -----------------------------
# PROMOUVOIR la meilleure version
# -----------------------------
# Trouve la version avec le meilleur R² parmi tous les runs
best_version = None
best_r2 = -999

for v in versions:
    run = client.get_run(v.run_id)
    r2 = run.data.metrics.get("r2", -999)
    print(f"\n  📊 Version {v.version} → R²: {r2:.4f}")
    if r2 > best_r2:
        best_r2 = r2
        best_version = v.version

print(f"\n🏆 Meilleure version : {best_version} (R²: {best_r2:.4f})")

# Passe en Staging d'abord
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=best_version,
    stage="Staging",
    archive_existing_versions=False
)
print(f"✅ Version {best_version} → Staging")

# Puis en Production
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=best_version,
    stage="Production",
    archive_existing_versions=True  # Archive les anciennes versions en Production
)
print(f"🚀 Version {best_version} → Production")
print(f"\n🎯 Modèle accessible via : models:/{MODEL_NAME}/Production")