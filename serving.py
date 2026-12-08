"""serving.py - Fonctions légères de prédiction (API FastAPI + image Docker).

Ne dépend que de numpy, pandas, joblib et (optionnellement) mlflow : l'image
Docker n'embarque donc ni Prefect, ni matplotlib, ni le code d'entraînement.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BINS = [0, 34, 45, 100]  # (0-34] (34-45] (45-100]
LABELS = ["temps partiel (<35 h)", "normal (35-45 h)", "heures sup. (>45 h)"]
SHORT = ["temps partiel", "normal", "heures sup."]


def engineer_features(df):
    """Crée sex_male, is_us, has_capital_gain/loss, income_high (sans apprentissage)."""
    df = df.copy()
    df["sex_male"] = (df["sex"] == "Male").astype(int)
    df["is_us"] = np.where(
        df["native-country"].isna(),
        np.nan,
        (df["native-country"] == "United-States").astype(float),
    )
    df["has_capital_gain"] = (df["capital-gain"] > 0).astype(int)
    df["has_capital_loss"] = (df["capital-loss"] > 0).astype(int)
    df["income_high"] = (df["income"] == ">50K").astype(int)
    return df.drop(columns=["sex", "native-country", "income"])


def load_artifacts(mlflow_model_dir, preprocess_path, fallback_model_path=None):
    """Charge le modèle et le préprocesseur.

    Priorité au modèle MLflow exporté (dossier contenant un fichier MLmodel) ;
    sinon, le fichier joblib local (développement hors Docker).

    Returns:
        (model, preprocess, info) où info décrit la source du modèle.
    """
    model_dir = Path(mlflow_model_dir)
    if (model_dir / "MLmodel").exists():
        import mlflow.sklearn  # pylint: disable=import-outside-toplevel

        model = mlflow.sklearn.load_model(str(model_dir))
        info_file = model_dir.parent / "model_info.json"
        info = json.loads(info_file.read_text()) if info_file.exists() else {}
        info["source"] = "mlflow"
    elif fallback_model_path and Path(fallback_model_path).exists():
        model = joblib.load(fallback_model_path)["model"]
        info = {"source": "joblib", "path": str(fallback_model_path)}
    else:
        raise FileNotFoundError("Aucun modèle trouvé (ni MLflow, ni joblib).")
    return model, joblib.load(preprocess_path), info


def predict_records(records, model, preprocess):
    """Prédit le profil de chaque personne (liste de dicts aux colonnes du jeu Adult)."""
    raw = pd.DataFrame(records).replace({"?": np.nan, "": np.nan})
    X = pd.DataFrame(
        preprocess.transform(engineer_features(raw)),
        columns=preprocess.get_feature_names_out(),
    )
    preds = model.predict(X)
    probas = model.predict_proba(X)
    return [
        {
            "profil": int(p),
            "libelle": LABELS[int(p)],
            "probabilites": {SHORT[k]: round(float(pr[k]), 4) for k in range(3)},
        }
        for p, pr in zip(preds, probas)
    ]
