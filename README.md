<div align="center">

# 🌳 DataProphet — Pipeline MLOps

**Prédiction de l'année de plantation des arbres urbains**

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-3.12-orange?logo=mlflow)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue?logo=docker)](https://docker.com)
[![Airflow](https://img.shields.io/badge/Airflow-2.9.3-red?logo=apache-airflow)](https://airflow.apache.org)

</div>

---

## 📋 Table des matières

- [Vue d'ensemble](#-vue-densemble)
- [Architecture](#-architecture)
- [Stack technique](#-stack-technique)
- [Prérequis](#-prérequis)
- [Installation et démarrage](#-installation-et-démarrage)
- [Utilisation](#-utilisation)
- [Pipeline MLOps](#-pipeline-mlops)
- [Monitoring](#-monitoring)
- [Modèle ML](#-modèle-ml)
- [Structure du projet](#-structure-du-projet)
- [Variables d'environnement](#-variables-denvironnement)

---

## 🌍 Vue d'ensemble

DataProphet est un pipeline MLOps complet qui prédit l'**année de plantation d'arbres urbains** à partir de leurs caractéristiques botaniques et géographiques.

Le système intègre l'ensemble du cycle de vie d'un modèle ML en production :

- **Exposition** via une API REST FastAPI
- **Versioning** des modèles avec MLflow Registry
- **Monitoring** en temps réel avec Prometheus et Grafana
- **Réentraînement automatique** orchestré par Apache Airflow

> 💡 **Cas d'usage** : Une collectivité soumet les données d'un arbre (genre botanique, espèce, hauteur, localisation...) et reçoit instantanément une prédiction de son année de plantation.

---

## 🏗 Architecture

![alt text](image.png)

---

## 🛠 Stack technique

| Service | Image Docker | Port | Rôle |
|---------|-------------|------|------|
| **FastAPI** | `python:3.11-slim` (Dockerfile custom) | `8000` | API REST + prédictions ML |
| **MLflow** | `python:3.11-slim` (pip install mlflow) | `5000` | Tracking expériences + Model Registry |
| **Prometheus** | `prom/prometheus:latest` | `9090` | Collecte et stockage des métriques |
| **Grafana** | `grafana/grafana:latest` | `3000` | Dashboards de visualisation |
| **Airflow Webserver** | `apache/airflow:2.11.0` | `8081` | Interface web des DAGs |
| **Airflow Scheduler** | `apache/airflow:2.11.0` | `—` | Exécution planifiée des DAGs |
| **PostgreSQL** | `postgres:15` | `5432` | Base de données Airflow |

---

## ✅ Prérequis

- [Docker](https://docs.docker.com/get-docker/) et [Docker Compose](https://docs.docker.com/compose/) installés
- Python 3.11+ (pour les scripts hors Docker)
- 4 Go de RAM minimum recommandés

---

## 🚀 Installation et démarrage

### 1. Cloner le projet

```bash
git clone https://github.com/tristanmth/deploiement_modele_ML.git
cd dataprophet
```

### 2. Démarrer tous les services

```bash
docker compose up --build -d
```

> ⏳ Le premier démarrage prend 2-3 minutes (téléchargement des images et installation des dépendances).

### 3. Promouvoir le meilleur modèle en Production

```bash
python promote_model.py
```

### 4. Vérifier que tous les services sont actifs

```bash
docker compose ps
```

Tous les conteneurs doivent afficher `Up` ou `healthy`.

### 5. Accéder aux interfaces

| Interface | URL | Identifiants |
|-----------|-----|-------------|
| 📡 **API Swagger** | http://localhost:8000/docs | — |
| 🧪 **MLflow UI** | http://localhost:5000 | — |
| 📊 **Prometheus** | http://localhost:9090 | — |
| 📈 **Grafana** | http://localhost:3000 | `admin` / `admin` |
| ⚙️ **Airflow** | http://localhost:8081 | `admin` / `admin` |

---

## 💡 Utilisation

### Faire une prédiction

Via **Swagger UI** : http://localhost:8000/docs → `POST /api/predict` → *Try it out*

Via **curl** :

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "genre_bota": "Acer",
    "espece": "platanoides",
    "stadededeveloppement": "Adulte",
    "hauteurarbre": 12.5,
    "typenature": "Pleine terre",
    "latitude": 45.18,
    "longitude": 5.72
  }'
```

**Réponse :**

```json
{ "prediction": 1998 }
```

### Vérifier la santé de l'API

```bash
curl http://localhost:8000/health
```

### Simuler du trafic (pour animer les dashboards Grafana)

```bash
python simulate_traffic.py
```

### Réentraîner le modèle manuellement

```bash
python retrain.py
```

---

## 🔄 Pipeline MLOps

### Boucle de réentraînement continu

```
1. Un utilisateur corrige une prédiction incorrecte
           ↓
2. La correction est sauvée dans help_data/ (fichier .json)
           ↓
3. dag_preprocessing — valide et prépare les nouvelles données
           ↓
4. dag_retrain — fusionne base + feedback → entraîne → logue dans MLflow
           ↓
5. dag_deploy — compare R² → promeut en Staging si amélioration > 1%
           ↓
6. Validation manuelle dans MLflow UI → promotion en Production
           ↓
7. Redémarrage FastAPI → nouveau modèle chargé automatiquement
```

### DAGs Airflow

| DAG | Rôle | Schedule |
|-----|------|----------|
| `dag_preprocessing` | Valide les fichiers JSON de `help_data/` | Manuel |
| `dag_retrain` | Réentraîne et logue dans MLflow | Manuel |
| `dag_deploy` | Promeut en Production si R² s'améliore de > 1% | Manuel |
| `dag_mlops_weekly` | Orchestre les 3 DAGs ci-dessus en séquence | Lundi 6h00 *(désactivé par défaut)* |

**Activer le scheduling hebdomadaire** — décommenter dans `dag_mlops_weekly.py` :

```python
schedule="0 6 * * 1",   # lundi à 06h00
```

---

## 📊 Monitoring

### Métriques exposées par l'API

| Métrique | Type | Description |
|----------|------|-------------|
| `dataprophet_predictions_total` | Counter | Nombre de prédictions par label (`recent` / `ancien`) |
| `dataprophet_prediction_duration_seconds` | Histogram | Latence de chaque prédiction |
| `http_requests_total` | Counter | Requêtes HTTP par endpoint et code status |
| `http_request_duration_seconds` | Histogram | Latence HTTP par endpoint |

### Requêtes PromQL utiles

```promql
# Volume de prédictions par minute
rate(dataprophet_predictions_total[1m])

# Latence moyenne des prédictions
rate(dataprophet_prediction_duration_seconds_sum[1m])
/ rate(dataprophet_prediction_duration_seconds_count[1m])

# Répartition des labels prédits
dataprophet_predictions_total
```

### Configurer Grafana

1. Connexion : http://localhost:3000 → `admin` / `admin`
2. **Connections → Data sources → Add → Prometheus**
3. URL : `http://prometheus:9090` *(nom du service Docker, pas `localhost`)*
4. **Save & test** → ✅ Successfully queried

**Dashboard DataProphet — Monitoring Production** avec 3 panels :

| Panel | Type | Requête PromQL |
|-------|------|----------------|
| Volume de requêtes | Time series | `sum(rate(dataprophet_predictions_total[1m]))` |
| Latence moyenne | Time series | `sum(rate(dataprophet_prediction_duration_seconds_sum[1m]))/sum(rate(dataprophet_prediction_duration_seconds_count[1m]))` |
| Répartition des prédictions | Pie chart | `sum by (type) taprophet_predictions_total)`|

---

## 🤖 Modèle ML

| Paramètre | Valeur |
|-----------|--------|
| **Algorithme** | `RandomForestRegressor` (scikit-learn) |
| **Variable cible** | `anneedeplantation` |
| **Métriques d'évaluation** | R², RMSE, MAE |
| **Seuil de promotion Staging** | R² > 0.60 et amélioration vs Production |
| **Seuil de promotion Production** | R² amélioration > 1% |

**Features utilisées :**

| Feature | Type | Description |
|---------|------|-------------|
| `genre_bota` | Catégorielle | Genre botanique de l'arbre |
| `espece` | Catégorielle | Espèce botanique |
| `stadededeveloppement` | Catégorielle | Stade de développement |
| `hauteurarbre` | Numérique | Hauteur en mètres |
| `typenature` | Catégorielle | Type de nature du sol |
| `latitude` | Numérique | Latitude GPS |
| `longitude` | Numérique | Longitude GPS |

**Hyperparamètres :**

```python
n_estimators      = 15
max_depth         = 15
min_samples_split = 2
random_state      = 42
```

---

## 📁 Structure du projet

```
dataprophet/
├── main.py                    # API FastAPI — endpoints + chargement MLflow
├── schemas.py                 # Modèles Pydantic (input/output)
├── metrics.py                 # Métriques Prometheus (Counter + Histogram)
├── train.py                   # Entraînement initial du modèle
├── retrain.py                 # Réentraînement + promotion automatique Staging
├── promote_model.py           # Promotion manuelle vers Production
├── simulate_traffic.py        # Générateur de trafic pour tests Grafana
├── dags/
│   ├── dag_preprocessing.py   # Validation et préparation des données feedback
│   ├── dag_retrain.py         # Déclenchement du réentraînement
│   ├── dag_deploy.py          # Promotion conditionnelle Staging → Production
│   └── dag_mlops_weekly.py    # Orchestrateur hebdomadaire complet
├── help_data/                 # Corrections utilisateurs (.json) — feedback loop
├── mlflow_data/               # Artifacts MLflow et base SQLite
├── docker-compose.yml         # Orchestration de tous les services
├── Dockerfile                 # Image FastAPI
└── prometheus.yml             # Configuration scraping Prometheus
```

---

## 🔧 Variables d'environnement

| Variable | Valeur par défaut | Service concerné |
|----------|-------------------|-----------------|
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | FastAPI, Airflow |
| `GF_SECURITY_ADMIN_PASSWORD` | `admin` | Grafana |
| `AIRFLOW__CORE__EXECUTOR` | `LocalExecutor` | Airflow |
| `AIRFLOW__CORE__LOAD_EXAMPLES` | `false` | Airflow |
| `POSTGRES_USER` | `airflow` | PostgreSQL |
| `POSTGRES_PASSWORD` | `airflow` | PostgreSQL |

---

<div align="center">

Fait avec ❤️ par Tristan Mathon — DataProphet MLOps Pipeline

</div>
