"""Tests unitaires du pipeline (Atelier 3, étape 4)."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_pipeline import (  # noqa: E402  pylint: disable=wrong-import-position
    BINS,
    _build_preprocessor,
    _engineer_features,
    evaluate_model,
    train_model,
)


def _fake_people(n=300, seed=0):
    """Petit jeu de données synthétique au format Adult."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "workclass": rng.choice(["Private", "State-gov", np.nan], n),
            "education-num": rng.integers(1, 17, n),
            "marital-status": rng.choice(["Married-civ-spouse", "Never-married"], n),
            "occupation": rng.choice(["Sales", "Tech-support", np.nan], n),
            "relationship": rng.choice(["Husband", "Wife", "Own-child"], n),
            "race": rng.choice(["White", "Black"], n),
            "sex": rng.choice(["Male", "Female"], n),
            "capital-gain": rng.choice([0, 0, 5000], n),
            "capital-loss": rng.choice([0, 0, 1500], n),
            "native-country": rng.choice(["United-States", "Mexico", np.nan], n),
            "income": rng.choice(["<=50K", ">50K"], n),
        }
    )


def test_engineer_features_creates_binary_columns():
    df = _engineer_features(_fake_people(50))
    for col in ["sex_male", "has_capital_gain", "has_capital_loss", "income_high"]:
        assert set(df[col].unique()) <= {0, 1}
    assert "sex" not in df.columns and "income" not in df.columns


def test_preprocessor_has_no_missing_values():
    X = _engineer_features(_fake_people())
    out = _build_preprocessor().fit_transform(X)
    assert not np.isnan(out).any()


def test_target_bins_give_three_profiles():
    hours = pd.Series([20, 34, 35, 40, 45, 46, 60])
    profils = pd.cut(hours, BINS, labels=False).tolist()
    assert profils == [0, 0, 1, 1, 1, 2, 2]


def test_train_and_evaluate_return_metrics():
    X = pd.DataFrame(
        _build_preprocessor().fit_transform(_engineer_features(_fake_people()))
    )
    y = pd.Series(np.arange(len(X)) % 3)
    model = train_model(X, y, params={"n_estimators": 10})
    metrics = evaluate_model(model, X, y, verbose=False)
    assert 0 <= metrics["F1 macro"] <= 1
    assert set(model.classes_) == {0, 1, 2}
