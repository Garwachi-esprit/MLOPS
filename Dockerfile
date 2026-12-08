# Image de l'API FastAPI : prédiction du profil de charge de travail (Atelier 6)
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_MODEL_DIR=/app/artifacts/mlflow_model \
    PREPROCESS_PATH=/app/artifacts/preprocessing_artifacts.joblib

WORKDIR /app

# 1) Dépendances (couche mise en cache tant que requirements-docker.txt ne change pas)
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# 2) Code de l'API, interface web et artefacts MLflow exportés (modèle + préprocesseur)
COPY serving.py app.py ./
COPY static/ static/
COPY artifacts/ artifacts/

# 3) Exécution sans privilèges root
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# 4) Lancement du web service FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
