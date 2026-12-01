"""model_pipeline.py
Pipeline ML modulaire : classification du profil de charge de travail
hebdomadaire (temps partiel / normal / heures sup.) sur le jeu UCI Adult.

Fonctions principales (Atelier 2) :
    prepare_data()   -> charger, nettoyer, transformer, découper les données
    train_model()    -> entraîner le modèle (Random Forest)
    evaluate_model() -> évaluer les performances
    save_model()     -> sauvegarder le modèle avec joblib
    load_model()     -> recharger un modèle sauvegardé
"""

import inspect
import os
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Constantes (reprises du notebook)
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TARGET = "hours-per-week"
COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

BINS = [0, 34, 45, 100]  # (0-34] (34-45] (45-100]
LABELS = ["temps partiel (<35 h)", "normal (35-45 h)", "heures sup. (>45 h)"]
SHORT = ["temps partiel", "normal", "heures sup."]

NUM_STD = ["age", "education-num"]
NUM_LOG = ["capital-gain", "capital-loss"]
NUM_BIN = ["sex_male", "has_capital_gain", "has_capital_loss", "income_high"]
BIN_NAN = ["is_us"]
CAT_UNK = ["workclass", "occupation"]
CAT = ["marital-status", "relationship", "race"]

# Hyperparamètres du Random Forest. À remplacer par les "best_params"
# affichés dans votre notebook après la recherche (section B.4).
DEFAULT_RF_PARAMS = dict(
    n_estimators=200,
    max_depth=12,
    min_samples_split=20,
    min_samples_leaf=5,
    max_features=0.5,
)


# --------------------------------------------------------------------------
# Configuration MLflow (Atelier 5)
# --------------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT = "profils-charge-travail"
REGISTERED_MODEL_NAME = "classifieur-profils-charge"

# Noms de métriques compatibles MLflow (sans espace ni accent)
METRIC_KEYS = {
    "Accuracy": "accuracy",
    "Accuracy équilibrée": "balanced_accuracy",
    "F1 macro": "f1_macro",
    "AUC": "auc_ovr",
    "Rappel temps partiel": "recall_temps_partiel",
    "Rappel normal": "recall_normal",
    "Rappel heures sup.": "recall_heures_sup",
}


def setup_mlflow(experiment=MLFLOW_EXPERIMENT, tracking_uri=MLFLOW_TRACKING_URI):
    """Configure MLflow : backend de stockage (SQLite) et nom de l'expérience."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    print(f"[mlflow] tracking = {tracking_uri} | expérience = {experiment}")


def _mlflow_on():
    """True si un run MLflow est actif (les fonctions ne loguent que dans ce cas)."""
    return mlflow.active_run() is not None


# --------------------------------------------------------------------------
# Fonctions internes
# --------------------------------------------------------------------------
def _load_raw(data_dir):
    """Charge et fusionne adult.data et adult.test."""
    data_dir = Path(data_dir)
    kw = dict(names=COLUMNS, sep=r",\s*", engine="python", na_values="?")
    train_raw = pd.read_csv(data_dir / "adult.data", **kw)
    test_raw = pd.read_csv(data_dir / "adult.test", skiprows=1, **kw)
    test_raw["income"] = test_raw["income"].str.rstrip(".")
    return pd.concat([train_raw, test_raw], ignore_index=True)


def _clean_and_engineer(df):
    """Nettoyage (doublons, colonnes inutiles) + ingénierie des variables."""
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=["education", "fnlwgt"])
    return _engineer_features(df)


def _engineer_features(df):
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


def _build_preprocessor():
    """ColumnTransformer : imputation -> encodage -> mise à l'échelle."""

    def ohe():
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False
        )

    return ColumnTransformer(
        [
            ("num_std", StandardScaler(), NUM_STD),
            (
                "num_log",
                Pipeline(
                    [
                        (
                            "log",
                            FunctionTransformer(
                                np.log1p, feature_names_out="one-to-one"
                            ),
                        ),
                        ("sc", StandardScaler()),
                    ]
                ),
                NUM_LOG,
            ),
            ("bin", "passthrough", NUM_BIN),
            ("bin_nan", SimpleImputer(strategy="most_frequent"), BIN_NAN),
            (
                "cat_unk",
                Pipeline(
                    [
                        (
                            "imp",
                            SimpleImputer(strategy="constant", fill_value="Unknown"),
                        ),
                        ("ohe", ohe()),
                    ]
                ),
                CAT_UNK,
            ),
            ("cat", ohe(), CAT),
        ],
        verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------
# Les 5 fonctions demandées
# --------------------------------------------------------------------------
def prepare_data(data_dir="data", out_dir="prepared", save=True):
    """Charge, nettoie et transforme les données.

    Args:
        data_dir: dossier contenant adult.data et adult.test.
        out_dir: dossier où sauvegarder les données préparées.
        save: si True, écrit les CSV et le préprocesseur dans out_dir.

    Returns:
        X_train, X_test (DataFrames encodés), y_train, y_test (Series 0/1/2
        = temps partiel / normal / heures sup.), preprocess (ajusté).
    """
    df = _clean_and_engineer(_load_raw(data_dir))

    X = df.drop(columns=[TARGET])
    hours = df[TARGET]
    strata = pd.cut(hours, bins=[0, 35, 40, 50, 100])  # stratification du notebook
    X_tr, X_te, h_tr, h_te = train_test_split(
        X, hours, test_size=0.20, random_state=RANDOM_STATE, stratify=strata
    )

    # Cible à 3 profils
    y_train = pd.cut(h_tr, BINS, labels=False).astype(int)
    y_test = pd.cut(h_te, BINS, labels=False).astype(int)

    # Le préprocesseur est ajusté sur l'ENTRAÎNEMENT uniquement
    preprocess = _build_preprocessor().fit(X_tr)
    names = preprocess.get_feature_names_out()
    X_train = pd.DataFrame(preprocess.transform(X_tr), columns=names, index=X_tr.index)
    X_test = pd.DataFrame(preprocess.transform(X_te), columns=names, index=X_te.index)

    if _mlflow_on():
        mlflow.log_params(
            {
                "n_train": len(X_train),
                "n_test": len(X_test),
                "n_features": X_train.shape[1],
                "test_size": 0.20,
                "seuils_profils": "35h / 45h",
            }
        )

    if save:
        out = Path(out_dir)
        out.mkdir(exist_ok=True)
        X_train.to_csv(out / "X_train_prepared.csv", index=False)
        X_test.to_csv(out / "X_test_prepared.csv", index=False)
        y_train.to_csv(out / "y_train.csv", index=False)
        y_test.to_csv(out / "y_test.csv", index=False)
        joblib.dump(preprocess, out / "preprocessing_artifacts.joblib")
        print(
            f"[prepare] données sauvegardées dans '{out}/' "
            f"(train={X_train.shape}, test={X_test.shape})"
        )
    return X_train, X_test, y_train, y_test, preprocess


def load_prepared(out_dir="prepared"):
    """Recharge les données déjà préparées par prepare_data()."""
    out = Path(out_dir)
    X_train = pd.read_csv(out / "X_train_prepared.csv")
    X_test = pd.read_csv(out / "X_test_prepared.csv")
    y_train = pd.read_csv(out / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(out / "y_test.csv").squeeze("columns")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, params=None):
    """Entraîne un Random Forest avec classes pondérées ('balanced').

    Args:
        X_train, y_train: données d'entraînement.
        params: dict d'hyperparamètres (sinon DEFAULT_RF_PARAMS).

    Returns:
        Le modèle entraîné.
    """
    p = {**DEFAULT_RF_PARAMS, **(params or {})}
    model = RandomForestClassifier(
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, **p
    )
    model.fit(X_train, y_train)
    print(f"[train] Random Forest entraîné sur {len(X_train)} lignes")
    if _mlflow_on():
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_params(p)
    return model


def evaluate_model(model, X_test, y_test, verbose=True):
    """Évalue le modèle (F1 macro = métrique principale).

    Returns:
        dict de métriques : accuracy, accuracy équilibrée, F1 macro, AUC,
        rappel par profil.
    """
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    rec = recall_score(y_test, pred, average=None)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Accuracy équilibrée": balanced_accuracy_score(y_test, pred),
        "F1 macro": f1_score(y_test, pred, average="macro"),
        "AUC": roc_auc_score(y_test, proba, multi_class="ovr"),
        "Rappel temps partiel": rec[0],
        "Rappel normal": rec[1],
        "Rappel heures sup.": rec[2],
    }
    if verbose:
        print("[evaluate] métriques sur le jeu de test :")
        for k, v in metrics.items():
            print(f"   {k:22s}: {v:.3f}")
        print(classification_report(y_test, pred, target_names=SHORT, digits=3))
        print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
        print(confusion_matrix(y_test, pred))
    if _mlflow_on():
        _log_evaluation_to_mlflow(metrics, y_test, pred)
    return metrics


def _log_evaluation_to_mlflow(metrics, y_test, pred):
    """Logue les métriques, la matrice de confusion et le rapport dans MLflow."""
    mlflow.log_metrics({METRIC_KEYS[k]: float(v) for k, v in metrics.items()})
    cm = confusion_matrix(y_test, pred)
    fig = Figure(figsize=(5.5, 4.5))
    ax = fig.add_subplot()
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), SHORT)
    ax.set_yticks(range(3), SHORT)
    for (r, c), v in np.ndenumerate(cm):
        ax.text(
            c,
            r,
            str(v),
            ha="center",
            va="center",
            color="white" if v > cm.max() / 2 else "black",
        )
    ax.set_xlabel("Profil prédit")
    ax.set_ylabel("Profil réel")
    ax.set_title("Matrice de confusion (test)")
    fig.tight_layout()
    mlflow.log_figure(fig, "evaluation/matrice_confusion.png")
    report = classification_report(y_test, pred, target_names=SHORT, digits=3)
    mlflow.log_text(report, "evaluation/classification_report.txt")


def save_model(
    model,
    path="models/best_classifier_profils.joblib",
    features=None,
    input_example=None,
):
    """Sauvegarde le modèle (et ses métadonnées) avec joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": list(features) if features is not None else None,
            "classes": LABELS,
            "bins": BINS,
        },
        path,
    )
    print(f"[save] modèle sauvegardé : {path}")
    if _mlflow_on():
        log_model_to_mlflow(model, path, input_example)
    return path


def log_model_to_mlflow(model, path, input_example=None):
    """Enregistre le modèle dans MLflow (format sklearn + Model Registry) et ses fichiers."""
    kwargs = {
        "input_example": input_example,
        "registered_model_name": REGISTERED_MODEL_NAME,
    }
    # MLflow >= 3.x sauvegarde avec skops : on déclare le type d'arbre (modèle créé par nous)
    if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
        kwargs["skops_trusted_types"] = ["sklearn.tree._tree.Tree"]
    mlflow.sklearn.log_model(model, name="model", **kwargs)
    mlflow.log_artifact(str(path), artifact_path="joblib")
    prep = Path("prepared/preprocessing_artifacts.joblib")
    if prep.exists():
        mlflow.log_artifact(str(prep), artifact_path="joblib")
    print(f"[mlflow] modèle enregistré sous '{REGISTERED_MODEL_NAME}'")


def load_model(path="models/best_classifier_profils.joblib"):
    """Charge un modèle sauvegardé par save_model() et retourne l'estimateur."""
    payload = joblib.load(path)
    print(f"[load] modèle chargé : {path}")
    return payload["model"]


# --------------------------------------------------------------------------
# Prédiction sur de nouvelles données (utilisée par l'API FastAPI - Atelier 4)
# --------------------------------------------------------------------------
def predict_profile(
    records,
    model_path="models/best_classifier_profils.joblib",
    preprocess_path="prepared/preprocessing_artifacts.joblib",
):
    """Prédit le profil de charge de travail de nouvelles personnes.

    Args:
        records: liste de dicts avec les colonnes brutes du jeu Adult
            (age, workclass, education-num, marital-status, occupation,
            relationship, race, sex, capital-gain, capital-loss,
            native-country, income).
        model_path: modèle sauvegardé par save_model().
        preprocess_path: préprocesseur sauvegardé par prepare_data().

    Returns:
        Liste de dicts : profil (0/1/2), libellé et probabilités par profil.
    """
    model = joblib.load(model_path)["model"]
    preprocess = joblib.load(preprocess_path)
    raw = pd.DataFrame(records).replace({"?": np.nan, "": np.nan})
    features = _engineer_features(raw)
    X = pd.DataFrame(
        preprocess.transform(features), columns=preprocess.get_feature_names_out()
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
