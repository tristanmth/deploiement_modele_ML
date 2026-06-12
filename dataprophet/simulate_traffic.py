import requests
import time
import random

data = {
    "genre_bota": "Acer",
    "espece": "platanoides",
    "stadededeveloppement": "Adulte",
    "hauteurarbre": 2.5,
    "typenature": "Pleine terre",
    "latitude": 45.18,
    "longitude": 5.72
}

for i in range(20):
    r = requests.post("http://localhost:8000/api/predict", json=data)
    print(f"Requête {i+1} → {r.json()}")
    time.sleep(0.5)