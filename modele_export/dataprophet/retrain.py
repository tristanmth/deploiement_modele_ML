def retrain():
        
    import os
    import glob
    import warnings
    from math import sqrt

    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    from mlflow.models import infer_signature

    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    warnings.filterwarnings("ignore")

    # -----------------------------
    # CONFIG
    # -----------------------------
    MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    EXPERIMENT_NAME   = "arbre-prediction-retrain"
    MODEL_NAME        = "DataProphet"
    TARGET_COL        = "anneedeplantation"
    R2_STAGING_THRESHOLD = 0.60   # <-- seuil : nouvelle version promue en Staging si R² > ce seuil
    HELP_DATA_DIR     = "help_data"
    BASE_DATA_PATH    = os.path.join(os.path.dirname(__file__), "data", "data.pkl")
    
    if not os.path.exists(BASE_DATA_PATH):
        raise FileNotFoundError(f"Dataset introuvable: {BASE_DATA_PATH}")
    
    PARAMS = {
        "n_estimators":     15,
        "max_depth":        15,
        "min_samples_split": 2,
    }

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    # -----------------------------
    # 1. CHARGEMENT DES DONNÉES
    # -----------------------------
    print("📂 Chargement des données de base...")
    df_base = pd.read_pickle(BASE_DATA_PATH)

    # 2. FUSION AVEC LES DONNÉES DE FEEDBACK (help_data/)
    feedback_files = glob.glob(os.path.join(HELP_DATA_DIR, "*.pkl")) + \
                    glob.glob(os.path.join(HELP_DATA_DIR, "*.csv"))

    if feedback_files:
        print(f"📬 {len(feedback_files)} fichier(s) de feedback trouvé(s) dans {HELP_DATA_DIR}/")
        dfs = [df_base]
        for f in feedback_files:
            try:
                chunk = pd.read_pickle(f) if f.endswith(".pkl") else pd.read_csv(f)
                dfs.append(chunk)
                print(f"   ✅ {f} chargé ({len(chunk)} lignes)")
            except Exception as e:
                print(f"   ⚠️  Impossible de lire {f} : {e}")
        df = pd.concat(dfs, ignore_index=True)
        print(f"📊 Dataset final : {len(df)} lignes (base + feedback)")
    else:
        print(f"📭 Aucun feedback dans {HELP_DATA_DIR}/ — entraînement sur les données de base uniquement")
        df = df_base

    # -----------------------------
    # 3. PRÉPARATION
    # -----------------------------
    df = df.dropna(subset=[TARGET_COL])
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    numeric_features     = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = X.select_dtypes(include=["object"]).columns

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -----------------------------
    # 4. ENTRAÎNEMENT + LOG MLFLOW
    # -----------------------------
    print("\n🚀 Lancement du run MLflow...")
    with mlflow.start_run() as run:
        mlflow.log_params(PARAMS)
        mlflow.log_param("feedback_files_count", len(feedback_files))
        mlflow.log_param("total_rows", len(df))

        model = Pipeline([
            ("preprocessor", ColumnTransformer([
                ("num", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler",  StandardScaler()),
                ]), numeric_features),
                ("cat", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot",  OneHotEncoder(handle_unknown="ignore")),
                ]), categorical_features),
            ])),
            ("model", RandomForestRegressor(
                n_estimators=PARAMS["n_estimators"],
                max_depth=PARAMS["max_depth"],
                min_samples_split=PARAMS["min_samples_split"],
                random_state=42,
                n_jobs=-1,
            )),
        ])

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rmse = sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)
        r2   = r2_score(y_test, y_pred)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae",  mae)
        mlflow.log_metric("r2",   r2)

        signature = infer_signature(X_train, model.predict(X_train))
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            registered_model_name=MODEL_NAME,
        )

        new_version = model_info.registered_model_version
        print(f"\n📦 Nouvelle version enregistrée : v{new_version}")
        print(f"   RMSE : {rmse:.4f} | MAE : {mae:.4f} | R² : {r2:.4f}")

    # -----------------------------
    # 5. COMPARAISON AVEC LA PRODUCTION
    # -----------------------------
    print("\n🔍 Comparaison avec le modèle en Production...")

    prod_r2 = None
    try:
        prod_versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        if prod_versions:
            prod_run_id = prod_versions[0].run_id
            prod_run    = client.get_run(prod_run_id)
            prod_r2     = prod_run.data.metrics.get("r2")
            print(f"   Production actuelle : v{prod_versions[0].version} | R² : {prod_r2:.4f}")
        else:
            print("   Aucun modèle en Production — comparaison impossible")
    except Exception as e:
        print(f"   ⚠️  Impossible de récupérer la version Production : {e}")

    # -----------------------------
    # 6. PROMOTION AUTOMATIQUE EN STAGING
    # -----------------------------
    promote = False

    if r2 >= R2_STAGING_THRESHOLD:
        if prod_r2 is None or r2 > prod_r2:
            promote = True
        else:
            print(f"\n⏸️  Nouveau R² ({r2:.4f}) n'améliore pas la Production ({prod_r2:.4f}) — pas de promotion")
    else:
        print(f"\n⏸️  R² ({r2:.4f}) sous le seuil ({R2_STAGING_THRESHOLD}) — pas de promotion")

    if promote:
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=new_version,
            stage="Staging",
            archive_existing_versions=False,
        )
        print(f"\n✅ v{new_version} promue en Staging (R² : {r2:.4f} > seuil {R2_STAGING_THRESHOLD})")
        print("   👉 Vérifiez dans l'UI MLflow puis promouvez manuellement en Production si validé.")
    else:
        print(f"\n📌 v{new_version} reste en None — pas promue.")

    print("\n🏁 retrain.py terminé.")

if __name__ == "__main__":
    retrain()