from fastapi import FastAPI
import uvicorn

from schemas import CustomerFeatures, PredictionResponse

app = FastAPI(
    title="API Modèle ML",
    description="API permettant d'exposer un modèle de machine learning",
    version="1.0"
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

    # 🔥 prédiction factice (logique simple en attendant ton modèle)
    fake = 1 if features.latitude > 45 else 0

    label = "Arbre urbain" if fake == 1 else "Arbre rural"

    return PredictionResponse(
        prediction=fake,
        label=label
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)