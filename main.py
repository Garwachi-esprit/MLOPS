"""main.py - Exécute les étapes du pipeline via des arguments CLI.

Exemples :
    python main.py --step prepare
    python main.py --step train
    python main.py --step evaluate
    python main.py --step load
    python main.py --step save --save-path models/backup_model.joblib
    python main.py --step predict --n 10
    python main.py --step all
"""

import argparse

from model_pipeline import (
    SHORT,
    evaluate_model,
    load_model,
    load_prepared,
    prepare_data,
    save_model,
    train_model,
)

MODEL_PATH = "models/best_classifier_profils.joblib"
STEPS = ["prepare", "train", "evaluate", "load", "save", "predict", "all"]


def step_prepare(args):
    """Étape 1 : préparer les données."""
    prepare_data(args.data_dir, args.out_dir)


def step_train(args):
    """Étape 2 : entraîner puis sauvegarder le modèle."""
    X_train, _, y_train, _ = load_prepared(args.out_dir)
    model = train_model(X_train, y_train)
    save_model(model, args.model_path, features=X_train.columns)


def step_evaluate(args):
    """Étape 3 : charger le modèle et l'évaluer sur le jeu de test."""
    _, X_test, _, y_test = load_prepared(args.out_dir)
    model = load_model(args.model_path)
    evaluate_model(model, X_test, y_test)


def step_load(args):
    """Charger le modèle sauvegardé et afficher ses informations."""
    model = load_model(args.model_path)
    print(f"   Type de modèle      : {type(model).__name__}")
    print(f"   Nombre d'arbres     : {model.n_estimators}")
    print(f"   Profondeur maximale : {model.max_depth}")
    print(f"   Nombre de variables : {model.n_features_in_}")
    print(f"   Classes             : {[int(c) for c in model.classes_]} = {SHORT}")


def step_save(args):
    """Charger le modèle puis en sauvegarder une copie (sauvegarde / export)."""
    model = load_model(args.model_path)
    X_train, _, _, _ = load_prepared(args.out_dir)
    save_model(model, args.save_path, features=X_train.columns)


def step_predict(args):
    """Charger le modèle et prédire le profil de quelques lignes du test."""
    _, X_test, _, y_test = load_prepared(args.out_dir)
    model = load_model(args.model_path)
    preds = model.predict(X_test.head(args.n))
    print(f"[predict] {args.n} premières lignes du jeu de test :")
    print(f"   {'#':>3}  {'profil prédit':15s} {'profil réel':15s}")
    for i, (p, r) in enumerate(zip(preds, y_test.head(args.n)), 1):
        mark = "OK" if p == r else "--"
        print(f"   {i:>3}  {SHORT[p]:15s} {SHORT[r]:15s} {mark}")


def main():
    """Lit l'argument --step et lance l'étape correspondante."""
    parser = argparse.ArgumentParser(
        description="Pipeline ML - profils de charge de travail"
    )
    parser.add_argument("--step", required=True, choices=STEPS, help="étape à exécuter")
    parser.add_argument(
        "--data-dir", default="data", help="dossier de adult.data / adult.test"
    )
    parser.add_argument(
        "--out-dir", default="prepared", help="dossier des données préparées"
    )
    parser.add_argument(
        "--model-path", default=MODEL_PATH, help="chemin du modèle .joblib"
    )
    parser.add_argument(
        "--save-path",
        default="models/backup_model.joblib",
        help="chemin de la copie (étape save)",
    )
    parser.add_argument(
        "--n", type=int, default=10, help="nombre de lignes à prédire (étape predict)"
    )
    args = parser.parse_args()

    actions = {
        "prepare": step_prepare,
        "train": step_train,
        "evaluate": step_evaluate,
        "load": step_load,
        "save": step_save,
        "predict": step_predict,
    }

    if args.step == "all":
        for name in ["prepare", "train", "evaluate", "predict"]:
            actions[name](args)
    else:
        actions[args.step](args)


if __name__ == "__main__":
    main()
