from fastapi import FastAPI
from fastapi.responses import Response
import uvicorn
from contextlib import asynccontextmanager
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import os
import time

from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from prometheus_fastapi_instrumentator import Instrumentator
from schemas import CustomerFeatures, PredictionResponse
from metrics import prediction_counter, prediction_duration

import json
import uuid
from schemas import CustomerFeatures, PredictionResponse, HelpData

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    # ---- STARTUP ----
    MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(MLFLOW_URI)
    model = mlflow.sklearn.load_model("models:/DataProphet/Production")
    print("✅ Modèle chargé depuis MLflow Registry (Production)")
    yield
    # ---- SHUTDOWN ----
    print("Arrêt de l'API")

app = FastAPI(
    title="API Modèle ML",
    description="API permettant d'exposer un modèle de machine learning",
    version="1.0",
    lifespan=lifespan
)

Instrumentator().instrument(app).expose(app)

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "message": "Service actif"
    }

@app.get("/")
async def root():
    return {"message": "API en ligne"}

@app.get("/metrics/custom")
async def custom_metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

@app.post("/api/helpdata")
async def save_help_data(data: HelpData):

    os.makedirs("help_data", exist_ok=True)

    filename = f"help_data/{uuid.uuid4()}.json"

    payload = data.dict()

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)

    return {
        "message": "Feedback enregistré",
        "file": filename
    }

@app.post("/api/predict", response_model=PredictionResponse)
async def predict(features: CustomerFeatures):
    start = time.time()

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

    # Label : récent si année > 2000, ancien sinon
    result_label = "recent" if int(pred) > 2000 else "ancien"

    # Alimentation des métriques custom
    prediction_counter.labels(result=result_label).inc()
    prediction_duration.observe(time.time() - start)

    return PredictionResponse(
        prediction=int(pred),
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)