# MLOps - Profil de charge de travail (Ateliers 3 et 4)

## Fichiers
| Fichier | Rôle |
|---|---|
| `model_pipeline.py` | fonctions ML (Atelier 2) + `predict_profile()` pour l'API |
| `main.py` | étapes via CLI (Atelier 2) |
| `pipeline_prefect.py` | tasks et flows Prefect : `code`, `train`, `evaluate`, `all`, `api` (Atelier 3 + 4) |
| `deploiement_prefect.py` | planification quotidienne des flows (Atelier 3, étape 5) |
| `app.py` | API FastAPI : `GET /`, `POST /predict`, `POST /retrain` (Atelier 4) |
| `tests/test_model_pipeline.py` | 4 tests unitaires (pytest) |
| `requirements.txt` | dépendances |

## Installation (WSL)
```bash
cd ~/ml_project
source venv/bin/activate
pip install -r requirements.txt
```

## Atelier 3 - Prefect
```bash
python pipeline_prefect.py --flow code       # formatage, qualité, sécurité, tests
python pipeline_prefect.py --flow train      # préparation + entraînement + sauvegarde
python pipeline_prefect.py --flow evaluate   # chargement + évaluation
python pipeline_prefect.py --flow all        # tout
```
Planification (3 terminaux) :
```bash
# Terminal 1
prefect server start                         # UI : http://localhost:4200
# Terminal 2
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
python deploiement_prefect.py
# Terminal 3
prefect deployment ls
prefect deployment run 'all/ml-pipeline-all'
prefect deployment run 'train/ml-pipeline-train'
```

## Atelier 4 - FastAPI
```bash
python pipeline_prefect.py --flow train      # il faut un modèle entraîné
python pipeline_prefect.py --flow api        # ou : uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
Ouvrir http://127.0.0.1:8000/docs → `POST /predict` → Try it out → Execute.

Exemple :
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"age":19,"workclass":"Private","education_num":9,"marital_status":"Never-married","occupation":"Other-service","relationship":"Own-child","race":"White","sex":"Female","income":"<=50K"}'
```
Réponse : `{"profil": 0, "libelle": "temps partiel (<35 h)", "probabilites": {...}}`

## Atelier 5 - MLflow
```bash
python pipeline_prefect.py --flow all          # pipeline complet, suivi dans MLflow
python pipeline_prefect.py --flow experiences  # compare 3 configurations
python pipeline_prefect.py --flow mlflow       # interface : http://127.0.0.1:5000
```
- Suivi : paramètres (`mlflow.log_param`), métriques (`mlflow.log_metric`), matrice de confusion et rapport (artefacts)
- Modèles : `mlflow.sklearn.log_model`, enregistrés dans le Model Registry sous `classifieur-profils-charge`
- Backend : SQLite (`sqlite:///mlflow.db`)
- Si le port 8000 est occupé : `API_PORT=8001 python pipeline_prefect.py --flow api`

## Atelier 6 - Docker
Image : `mohamed_aziz_garwachi_4dasi9_mlops` · Docker Hub : [garwachi/mohamed_aziz_garwachi_4dasi9_mlops](https://hub.docker.com/r/garwachi/mohamed_aziz_garwachi_4dasi9_mlops)

| Fichier | Rôle |
|---|---|
| `Dockerfile` | image de l'API (python:3.14-slim, utilisateur non-root, healthcheck) |
| `requirements-docker.txt` | dépendances de l'image seulement (sans Prefect ni entraînement) |
| `.dockerignore` | liste blanche : seuls le code de l'API, `static/` et `artifacts/` entrent dans l'image |
| `serving.py` | fonctions légères de prédiction (partagées avec `model_pipeline.py`) |
| `static/index.html` | interface web de test (`/ui`) |
| `Dockerfile.mlflow`, `docker-compose.yml` | image MLflow (suivi + registre) et lancement API + MLflow |

```bash
# CD complet avec Prefect : artefacts MLflow -> build -> run -> test -> push
docker login -u garwachi
python pipeline_prefect.py --flow cd            # --no-push pour ne pas publier

# Commandes manuelles équivalentes
docker build -t mohamed_aziz_garwachi_4dasi9_mlops .
docker run -d --name profils-api -p 8080:8000 mohamed_aziz_garwachi_4dasi9_mlops
docker tag mohamed_aziz_garwachi_4dasi9_mlops garwachi/mohamed_aziz_garwachi_4dasi9_mlops
docker push garwachi/mohamed_aziz_garwachi_4dasi9_mlops

# API + MLflow conteneurisés
docker compose up -d       # API : http://localhost:8080/ui  ·  MLflow : http://localhost:5001
```
