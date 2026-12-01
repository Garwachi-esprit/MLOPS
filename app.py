"""app.py - Exposition de la fonction predict via FastAPI (Atelier 4).

Lancement :  uvicorn app:app --reload --host 0.0.0.0 --port 8000
Docs      :  http://127.0.0.1:8000/docs
"""

from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from model_pipeline import (
    load_prepared,
    predict_profile,
    save_model,
    train_model,
    evaluate_model,
)

MODEL_PATH = "models/best_classifier_profils.joblib"
PREPROCESS_PATH = "prepared/preprocessing_artifacts.joblib"

app = FastAPI(
    title="API - Profil de charge de travail",
    description="Prédit le profil hebdomadaire d'une personne : "
    "temps partiel (<35 h), normal (35-45 h) ou heures sup. (>45 h).",
    version="1.0",
)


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


@app.get("/")
def accueil():
    """Vérifie que l'API fonctionne."""
    return {
        "message": "API profils de charge de travail - voir /docs",
        "modele_disponible": Path(MODEL_PATH).exists(),
    }


@app.post("/predict")
def predict(personne: Personne):
    """Prédit le profil de charge de travail d'une personne."""
    if not Path(MODEL_PATH).exists() or not Path(PREPROCESS_PATH).exists():
        raise HTTPException(
            status_code=503,
            detail="Modèle introuvable : lancez d'abord "
            "'python pipeline_prefect.py --flow train'.",
        )
    try:
        return predict_profile([personne.to_raw()], MODEL_PATH, PREPROCESS_PATH)[0]
    except Exception as exc:  # erreur claire renvoyée au client
        raise HTTPException(
            status_code=400, detail=f"Prédiction impossible : {exc}"
        ) from exc


@app.post("/retrain")
def retrain(params: RetrainParams):
    """(Perspective) Réentraîne le modèle avec de nouveaux hyperparamètres."""
    try:
        X_train, X_test, y_train, y_test = load_prepared("prepared")
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="Données préparées introuvables."
        ) from exc
    model = train_model(X_train, y_train, params=params.model_dump())
    save_model(model, MODEL_PATH, features=X_train.columns)
    metrics = evaluate_model(model, X_test, y_test, verbose=False)
    return {
        "message": "Modèle réentraîné et sauvegardé",
        "metriques": {k: round(float(v), 4) for k, v in metrics.items()},
    }
