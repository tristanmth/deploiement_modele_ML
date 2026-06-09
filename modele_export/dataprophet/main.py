from fastapi import FastAPI
import uvicorn
from contextlib import asynccontextmanager
import joblib
import numpy as np
import pandas as pd
import mlflow

from schemas import CustomerFeatures, PredictionResponse

mlflow.set_tracking_uri("http://localhost:5000")

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    # ---- STARTUP ----
    model = joblib.load("model.joblib")
    print("Modèle chargé en mémoire")

    yield

    # ---- SHUTDOWN ----
    print("Arrêt de l'API")


app = FastAPI(
    title="API Modèle ML",
    description="API permettant d'exposer un modèle de machine learning",
    version="1.0",
    lifespan=lifespan
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "message": "Service actif"
    }

@app.get("/")
async def root():
    return {"message": "API en ligne"}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(features: CustomerFeatures):

    X = pd.DataFrame([{
        "genre_bota": features.genre_bota,
        "espece": features.espece,
        "stadededeveloppement": features.stadededeveloppement,
        "hauteurarbre": features.hauteurarbre if features.hauteurarbre is not None else 0,
        "typenature": features.typenature if features.typenature is not None else "unknown",
        "latitude": features.latitude,
        "longitude": features.longitude 
    }])

    pred = model.predict(X)[0]

    with mlflow.start_run():
        mlflow.log_param("genre_bota", features.genre_bota)
        mlflow.log_param("espece", features.espece)
        mlflow.log_param("stadededeveloppement", features.stadededeveloppement)
        mlflow.log_param("hauteurarbre", features.hauteurarbre)
        mlflow.log_param("typenature", features.typenature)

        mlflow.sklearn.log_model(model, "model")

    return PredictionResponse(
        prediction=int(pred),
        # label="OK" if pred ==1 else "KO"
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

