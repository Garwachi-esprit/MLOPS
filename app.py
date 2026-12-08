"""app.py - Exposition de la prédiction via FastAPI (Ateliers 4 et 6).

Lancement local :  uvicorn app:app --reload --host 0.0.0.0 --port 8000
Dans Docker     :  le modèle MLflow exporté est lu depuis artifacts/mlflow_model
Docs            :  http://127.0.0.1:8000/docs   |   Interface web : /ui
"""

import os
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from serving import load_artifacts, predict_records

# Artefacts MLflow (exportés par le flow Prefect 'cd') ; repli sur le joblib local
MLFLOW_MODEL_DIR = os.getenv("MLFLOW_MODEL_DIR", "artifacts/mlflow_model")
PREPROCESS_PATH = os.getenv("PREPROCESS_PATH", "artifacts/preprocessing_artifacts.joblib")
MODEL_PATH = "models/best_classifier_profils.joblib"
LOCAL_PREPROCESS_PATH = "prepared/preprocessing_artifacts.joblib"
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="API - Profil de charge de travail",
    description="Prédit le profil hebdomadaire d'une personne : "
    "temps partiel (<35 h), normal (35-45 h) ou heures sup. (>45 h).",
    version="2.0",
)

_STATE = {}


def get_model():
    """Charge le modèle une seule fois (artefacts MLflow en priorité)."""
    if "model" not in _STATE:
        preprocess = (
            PREPROCESS_PATH if Path(PREPROCESS_PATH).exists() else LOCAL_PREPROCESS_PATH
        )
        _STATE["model"], _STATE["preprocess"], _STATE["info"] = load_artifacts(
            MLFLOW_MODEL_DIR, preprocess, fallback_model_path=MODEL_PATH
        )
    return _STATE["model"], _STATE["preprocess"], _STATE["info"]


class Personne(BaseModel):
    """Caractéristiques d'une personne (format du jeu UCI Adult)."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "age": 45,
                "workclass": "Self-emp-not-inc",
                "education_num": 13,
                "marital_status": "Married-civ-spouse",
                "occupation": "Exec-managerial",
                "relationship": "Husband",
                "race": "White",
                "sex": "Male",
                "capital_gain": 0,
                "capital_loss": 0,
                "native_country": "United-States",
                "income": ">50K",
            }
        },
    )

    age: int = Field(..., ge=17, le=100)
    workclass: Optional[str] = Field(None, description="ex. Private, Self-emp-not-inc")
    education_num: int = Field(..., ge=1, le=16, description="niveau d'études (1-16)")
    marital_status: str = Field(
        ..., description="ex. Married-civ-spouse, Never-married"
    )
    occupation: Optional[str] = Field(None, description="ex. Exec-managerial, Sales")
    relationship: str = Field(..., description="ex. Husband, Wife, Own-child")
    race: str = Field("White")
    sex: Literal["Male", "Female"]
    capital_gain: int = Field(0, ge=0)
    capital_loss: int = Field(0, ge=0)
    native_country: Optional[str] = Field("United-States")
    income: Literal["<=50K", ">50K"] = "<=50K"

    def to_raw(self):
        """Convertit vers les noms de colonnes du jeu Adult."""
        return {
            "age": self.age,
            "workclass": self.workclass,
            "education-num": self.education_num,
            "marital-status": self.marital_status,
            "occupation": self.occupation,
            "relationship": self.relationship,
            "race": self.race,
            "sex": self.sex,
            "capital-gain": self.capital_gain,
            "capital-loss": self.capital_loss,
            "native-country": self.native_country,
            "income": self.income,
        }


class RetrainParams(BaseModel):
    """Hyperparamètres optionnels pour /retrain."""

    n_estimators: int = Field(200, ge=10, le=1000)
    max_depth: Optional[int] = Field(12, ge=2, le=50)
    min_samples_leaf: int = Field(5, ge=1, le=100)


@app.get("/", include_in_schema=False)
def accueil():
    """Redirige vers l'interface web."""
    return RedirectResponse("/ui")


@app.get("/ui", include_in_schema=False)
def interface_web():
    """Interface web pour tester la prédiction (Excellence - Atelier 6)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    """État du service et origine du modèle chargé."""
    try:
        _, _, info = get_model()
        return {"status": "ok", "modele": info}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict")
def predict(personne: Personne):
    """Prédit le profil de charge de travail d'une personne."""
    try:
        model, preprocess, _ = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Modèle introuvable : lancez d'abord "
            "'python pipeline_prefect.py --flow train'.",
        ) from exc
    try:
        return predict_records([personne.to_raw()], model, preprocess)[0]
    except Exception as exc:  # erreur claire renvoyée au client
        raise HTTPException(
            status_code=400, detail=f"Prédiction impossible : {exc}"
        ) from exc


@app.post("/retrain")
def retrain(params: RetrainParams):
    """(Perspective) Réentraîne le modèle (hors Docker : nécessite le code d'entraînement)."""
    try:
        # pylint: disable=import-outside-toplevel
        from model_pipeline import evaluate_model, load_prepared, save_model, train_model
    except ImportError as exc:
        raise HTTPException(
            status_code=501, detail="Réentraînement indisponible dans cette image."
        ) from exc
    try:
        X_train, X_test, y_train, y_test = load_prepared("prepared")
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="Données préparées introuvables."
        ) from exc
    model = train_model(X_train, y_train, params=params.model_dump())
    save_model(model, MODEL_PATH, features=X_train.columns)
    _STATE.clear()
    metrics = evaluate_model(model, X_test, y_test, verbose=False)
    return {
        "message": "Modèle réentraîné et sauvegardé",
        "metriques": {k: round(float(v), 4) for k, v in metrics.items()},
    }
