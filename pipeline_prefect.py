"""pipeline_prefect.py - Orchestration du pipeline ML avec Prefect (Atelier 3).

Flows disponibles :
    python pipeline_prefect.py --flow code       # formatage, qualité, sécurité, tests
    python pipeline_prefect.py --flow train      # préparation + entraînement + sauvegarde
    python pipeline_prefect.py --flow evaluate   # chargement + évaluation
    python pipeline_prefect.py --flow all        # code + données + modèle + évaluation
    python pipeline_prefect.py --flow api        # lance l'API FastAPI (Atelier 4)
"""

import argparse

# subprocess n'exécute que des commandes fixes, sans entrée utilisateur
import subprocess  # nosec B404
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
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
def train_task(X_train, y_train):
    """Entraîner le modèle (train_model)."""
    return train_model(X_train, y_train)


@task(name="sauvegarder-modele")
def save_task(model, features):
    """Sauvegarder le modèle (save_model)."""
    return str(save_model(model, MODEL_PATH, features=features))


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
    X_train, _, y_train, _ = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model, list(X_train.columns))


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Flow evaluate : chargement du modèle + évaluation."""
    from model_pipeline import load_prepared  # pylint: disable=import-outside-toplevel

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
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model, list(X_train.columns))
    return evaluate_task(model, X_test, y_test)


@flow(name="api", log_prints=True)
def api_flow():
    """Flow api : lance le service REST FastAPI."""
    run_api_task()


FLOWS = {
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "all": all_flow,
    "api": api_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML orchestré par Prefect")
    parser.add_argument(
        "--flow", required=True, choices=list(FLOWS), help="flow à exécuter"
    )
    FLOWS[parser.parse_args().flow]()
