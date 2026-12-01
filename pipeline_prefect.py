"""pipeline_prefect.py - Orchestration du pipeline ML avec Prefect (Atelier 3).

Flows disponibles :
    python pipeline_prefect.py --flow code       # formatage, qualité, sécurité, tests
    python pipeline_prefect.py --flow train      # préparation + entraînement + sauvegarde
    python pipeline_prefect.py --flow evaluate   # chargement + évaluation
    python pipeline_prefect.py --flow all        # code + données + modèle + évaluation
    python pipeline_prefect.py --flow api        # lance l'API FastAPI (Atelier 4)
    python pipeline_prefect.py --flow experiences  # compare 3 configurations (Atelier 5)
    python pipeline_prefect.py --flow mlflow     # lance l'interface MLflow (Atelier 5)
"""

import argparse
import os

# subprocess n'exécute que des commandes fixes, sans entrée utilisateur
import subprocess  # nosec B404
import sys

import mlflow
from prefect import flow, task

from model_pipeline import (
    MLFLOW_TRACKING_URI,
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    setup_mlflow,
    train_model,
)

MODEL_PATH = "models/best_classifier_profils.joblib"
# Les étapes qualité/sécurité ne visent QUE les fichiers du projet
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


def _run(cmd):
    """Exécute une commande shell, affiche sa sortie et retourne son code."""
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(
        cmd, capture_output=True, text=True, check=False
    )  # nosec B603
    print(result.stdout[-3000:] + result.stderr[-1500:])
    return result.returncode


# --------------------------------------------------------------------------
# Tasks liées au code
# --------------------------------------------------------------------------
@task(name="installer-dependances")
def install_dependencies():
    """1) Installer les dépendances listées dans requirements.txt."""
    code = _run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    )
    if code != 0:
        raise RuntimeError("Échec de l'installation des dépendances")


@task(name="formatage-code")
def format_code():
    """2) Formater le code avec black."""
    _run([sys.executable, "-m", "black", *CODE_FILES, "tests/"])


@task(name="qualite-code")
def check_quality():
    """3) Vérifier la qualité du code avec flake8 et pylint."""
    _run([sys.executable, "-m", "flake8", "--max-line-length=100", *CODE_FILES])
    _run(
        [
            sys.executable,
            "-m",
            "pylint",
            "--max-line-length=100",
            "--disable=C0103,R0913,R0914,R0917",
            "--fail-under=0",
            *CODE_FILES,
        ]
    )


@task(name="securite-code")
def check_security():
    """4) Analyser la sécurité du code avec bandit."""
    _run([sys.executable, "-m", "bandit", "-q", *CODE_FILES])


@task(name="tests-unitaires")
def run_tests():
    """5) Exécuter les tests unitaires avec pytest."""
    code = _run([sys.executable, "-m", "pytest", "-q", "tests/"])
    if code != 0:
        raise RuntimeError("Des tests unitaires ont échoué")


# --------------------------------------------------------------------------
# Tasks liées aux données et au modèle (appellent les fonctions du pipeline)
# --------------------------------------------------------------------------
@task(name="preparer-donnees")
def prepare_task():
    """Préparer les données (prepare_data)."""
    X_train, X_test, y_train, y_test, _ = prepare_data("data", "prepared")
    return X_train, X_test, y_train, y_test


@task(name="entrainer-modele")
def train_task(X_train, y_train, params=None):
    """Entraîner le modèle (train_model) ; les hyperparamètres sont logués dans MLflow."""
    return train_model(X_train, y_train, params=params)


@task(name="sauvegarder-modele")
def save_task(model, X_train):
    """Sauvegarder le modèle (save_model) et l'enregistrer dans MLflow."""
    path = save_model(
        model, MODEL_PATH, features=X_train.columns, input_example=X_train.head(3)
    )
    return str(path)


@task(name="charger-modele")
def load_task():
    """Charger le modèle depuis le disque (load_model)."""
    return load_model(MODEL_PATH)


@task(name="evaluer-modele")
def evaluate_task(model, X_test, y_test):
    """Évaluer le modèle (evaluate_model)."""
    metrics = evaluate_model(model, X_test, y_test)
    return {k: round(float(v), 4) for k, v in metrics.items()}


@task(name="lancer-api")
# 0.0.0.0 : API accessible depuis Windows (navigateur) en TP
def run_api_task(host="0.0.0.0", port=8000):  # nosec B104
    """Démarrer l'API FastAPI avec uvicorn (Atelier 4)."""
    _run_api = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    print(f"API disponible sur http://127.0.0.1:{port}/docs (Ctrl+C pour arrêter)")
    subprocess.run(_run_api, check=False)  # nosec B603


@task(name="lancer-mlflow-ui")
# 0.0.0.0 : interface accessible depuis Windows (navigateur) en TP
def run_mlflow_ui_task(host="0.0.0.0", port=5000):  # nosec B104
    """Démarrer l'interface MLflow avec le backend SQLite (Atelier 5)."""
    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        MLFLOW_TRACKING_URI,
        "--host",
        host,
        "--port",
        str(port),
    ]
    print(f"Interface MLflow sur http://127.0.0.1:{port} (Ctrl+C pour arrêter)")
    subprocess.run(cmd, check=False)  # nosec B603


# --------------------------------------------------------------------------
# Flows
# --------------------------------------------------------------------------
@flow(name="code", log_prints=True)
def code_flow():
    """Flow code : dépendances, formatage, qualité, sécurité, tests."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def train_flow():
    """Flow train : préparation des données + entraînement + sauvegarde."""
    setup_mlflow()
    with mlflow.start_run(run_name="train"):
        mlflow.set_tag("flow", "train")
        X_train, _, y_train, _ = prepare_task()
        model = train_task(X_train, y_train)
        save_task(model, X_train)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Flow evaluate : chargement du modèle + évaluation."""
    from model_pipeline import load_prepared  # pylint: disable=import-outside-toplevel

    setup_mlflow()
    with mlflow.start_run(run_name="evaluate"):
        mlflow.set_tag("flow", "evaluate")
        _, X_test, _, y_test = load_prepared("prepared")
        model = load_task()
        return evaluate_task(model, X_test, y_test)


@flow(name="all", log_prints=True)
def all_flow():
    """Flow all : étapes du code puis préparation, entraînement, sauvegarde, évaluation."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    setup_mlflow()
    with mlflow.start_run(run_name="all"):
        mlflow.set_tag("flow", "all")
        X_train, X_test, y_train, y_test = prepare_task()
        model = train_task(X_train, y_train)
        save_task(model, X_train)
        return evaluate_task(model, X_test, y_test)


# Configurations comparées dans MLflow (flow experiences)
EXPERIENCES = {
    "rf-100-arbres-prof8": {
        "n_estimators": 100,
        "max_depth": 8,
        "min_samples_leaf": 10,
    },
    "rf-200-arbres-prof12": {
        "n_estimators": 200,
        "max_depth": 12,
        "min_samples_leaf": 5,
    },
    "rf-300-arbres-prof16": {
        "n_estimators": 300,
        "max_depth": 16,
        "min_samples_leaf": 3,
    },
}


@flow(name="experiences", log_prints=True)
def experiences_flow():
    """Flow experiences : un run MLflow par configuration, pour comparer dans l'UI."""
    setup_mlflow()
    X_train, X_test, y_train, y_test = prepare_task()
    results = {}
    for name, params in EXPERIENCES.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("flow", "experiences")
            model = train_task(X_train, y_train, params)
            save_task(model, X_train)
            results[name] = evaluate_task(model, X_test, y_test)["F1 macro"]
    print("F1 macro par configuration :", results)
    return results


@flow(name="api", log_prints=True)
def api_flow():
    """Flow api : lance le service REST FastAPI (port 8000, ou API_PORT si défini)."""
    run_api_task(port=int(os.getenv("API_PORT", "8000")))


@flow(name="mlflow", log_prints=True)
def mlflow_ui_flow():
    """Flow mlflow : lance l'interface web MLflow."""
    run_mlflow_ui_task()


FLOWS = {
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "all": all_flow,
    "api": api_flow,
    "experiences": experiences_flow,
    "mlflow": mlflow_ui_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML orchestré par Prefect")
    parser.add_argument(
        "--flow", required=True, choices=list(FLOWS), help="flow à exécuter"
    )
    FLOWS[parser.parse_args().flow]()
