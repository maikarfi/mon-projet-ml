"""Découpage temporel, modèles candidats et réglage des hyperparamètres."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features.build_features import CATEGORIELLES, NUMERIQUES

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def decouper(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apprentissage, validation et test se suivent dans le temps.

    Un découpage aléatoire ferait apprendre au modèle des fraudes postérieures
    aux opérations qu'il doit juger : le score serait trop optimiste.
    """
    app = df[df["timestamp"] <= config.TRAIN_END]
    val = df[(df["timestamp"] > config.TRAIN_END) & (df["timestamp"] <= config.VALID_END)]
    test = df[df["timestamp"] > config.VALID_END]
    return app, val, test


def matrices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[NUMERIQUES + CATEGORIELLES].copy()
    for c in CATEGORIELLES:
        X[c] = X[c].astype("category")
    interdites = set(config.COLONNES_INTERDITES) & set(X.columns)
    assert not interdites, f"fuite : {interdites}"
    return X, df[config.TARGET]


def _preprocesseur() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORIELLES),
    ])


def modeles_candidats(ratio_desequilibre: float) -> dict:
    """Du plus simple au plus complexe. Le modèle naïf sert de plancher."""
    return {
        "Naif (classe majoritaire)": DummyClassifier(strategy="prior"),
        "Regression logistique": Pipeline([
            ("prep", _preprocesseur()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2_000, C=0.5)),
        ]),
        "Regression logistique + SMOTE": ImbPipeline([
            ("prep", _preprocesseur()),
            ("smote", SMOTE(sampling_strategy=0.1, random_state=config.SEED)),
            ("clf", LogisticRegression(max_iter=2_000, C=0.5)),
        ]),
        "Foret aleatoire": Pipeline([
            ("prep", _preprocesseur()),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                           class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=config.SEED)),
        ]),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=ratio_desequilibre,
            enable_categorical=True, tree_method="hist", eval_metric="aucpr",
            random_state=config.SEED, n_jobs=-1),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            scale_pos_weight=ratio_desequilibre, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=config.SEED, verbose=-1, n_jobs=-1),
    }


def score_isolation_forest(X_app: pd.DataFrame, X_eval: pd.DataFrame) -> np.ndarray:
    """Approche non supervisée : aucune étiquette n'est utilisée.

    Utile quand les étiquettes manquent, ce qui est fréquent au démarrage d'un
    dispositif anti-fraude ou sur un produit nouveau comme le paiement instantané.
    """
    prep = Pipeline([("prep", _preprocesseur())])
    A = prep.fit_transform(X_app)
    iso = IsolationForest(n_estimators=300, contamination="auto",
                          random_state=config.SEED, n_jobs=-1).fit(A)
    return -iso.score_samples(prep.transform(X_eval))


def regler_lightgbm(X_app, y_app, X_val, y_val, n_essais: int = 30) -> dict:
    """Recherche bayésienne (TPE) des hyperparamètres, jugée sur la validation."""
    def objectif(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 900, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 100, log=True),
        }
        m = lgb.LGBMClassifier(**params, subsample=0.8, subsample_freq=1,
                               random_state=config.SEED, verbose=-1, n_jobs=-1)
        m.fit(X_app, y_app)
        return average_precision_score(y_val, m.predict_proba(X_val)[:, 1])

    etude = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED))
    etude.optimize(objectif, n_trials=n_essais, show_progress_bar=False)
    return {"meilleurs_parametres": etude.best_params, "pr_auc_validation": etude.best_value,
            "historique": etude.trials_dataframe()[["number", "value"]]}
