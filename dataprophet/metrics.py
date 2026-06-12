from prometheus_client import Counter, Histogram

# Nombre total de prédictions — label "result" pour distinguer churn/stable
prediction_counter = Counter(
    "dataprophet_predictions_total",
    "Nombre total de prédictions effectuées",
    ["result"]  
)

# Durée de chaque prédiction en secondes
prediction_duration = Histogram(
    "dataprophet_prediction_duration_seconds",
    "Durée de traitement de chaque prédiction",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
)