"""Métriques adaptées aux classes très déséquilibrées et décision économique."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from statsmodels.stats.contingency_tables import mcnemar

from src import config


def metriques(y: np.ndarray, score: np.ndarray, seuil: float = 0.5) -> dict:
    """PR-AUC d'abord : avec 1 % de fraudes, l'exactitude et même la ROC-AUC
    paraissent excellentes pour des modèles médiocres."""
    pred = (score >= seuil).astype(int)
    return {
        "PR-AUC": average_precision_score(y, score),
        "ROC-AUC": roc_auc_score(y, score),
        "Precision": precision_score(y, pred, zero_division=0),
        "Rappel": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
    }


def rappel_a_precision(y, score, precision_min: float = 0.8) -> float:
    p, r, _ = precision_recall_curve(y, score)
    ok = p >= precision_min
    return float(r[ok].max()) if ok.any() else 0.0


def ic_bootstrap(y, score, n: int = 500, alpha: float = 0.05, graine: int = config.SEED) -> tuple:
    """Intervalle de confiance de la PR-AUC par rééchantillonnage."""
    rng = np.random.default_rng(graine)
    y, score = np.asarray(y), np.asarray(score)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        vals.append(average_precision_score(y[i], score[i]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def test_mcnemar(y, pred_a, pred_b) -> dict:
    """Les deux modèles se trompent-ils sur les mêmes opérations ?"""
    a_ok, b_ok = pred_a == y, pred_b == y
    table = [[np.sum(a_ok & b_ok), np.sum(a_ok & ~b_ok)],
             [np.sum(~a_ok & b_ok), np.sum(~a_ok & ~b_ok)]]
    res = mcnemar(table, exact=False, correction=True)
    return {"statistique": float(res.statistic), "p_valeur": float(res.pvalue), "table": table}


def cout_par_seuil(y, score, montants, cout_alerte: float = config.COUT_REVUE_ALERTE_XOF,
                   seuils: np.ndarray | None = None) -> pd.DataFrame:
    """Coût total pour chaque seuil : alertes à traiter + fraudes non arrêtées.

    Une fausse alerte coûte le temps d'un analyste. Une fraude ratée coûte son
    montant. Le seuil optimal n'est presque jamais 0,5.
    """
    seuils = np.unique(np.r_[np.geomspace(0.0002, 0.02, 21), np.linspace(0.02, 0.98, 49)]) if seuils is None else seuils
    y, score, montants = map(np.asarray, (y, score, montants))
    lignes = []
    for s in seuils:
        alerte = score >= s
        fp = np.sum(alerte & (y == 0))
        tp = np.sum(alerte & (y == 1))
        perte = montants[(~alerte) & (y == 1)].sum() * (1 - config.TAUX_RECUPERATION_FRAUDE)
        cout = alerte.sum() * cout_alerte + perte
        lignes.append({"seuil": s, "alertes": int(alerte.sum()), "vrais_positifs": int(tp),
                       "faux_positifs": int(fp), "perte_fraude_xof": perte,
                       "cout_revue_xof": alerte.sum() * cout_alerte, "cout_total_xof": cout,
                       "montant_fraude_evite_xof": montants[alerte & (y == 1)].sum()})
    return pd.DataFrame(lignes)


def performance_par_groupe(df: pd.DataFrame, score: np.ndarray, seuil: float, groupe: str) -> pd.DataFrame:
    """Le modèle détecte-t-il aussi bien dans chaque pays ou niveau KYC ?"""
    d = df.assign(score=score, alerte=(score >= seuil).astype(int))
    lignes = []
    for g, sous in d.groupby(groupe):
        n_fraude = int(sous[config.TARGET].sum())
        lignes.append({
            groupe: g, "operations": len(sous), "fraudes": n_fraude,
            "rappel": recall_score(sous[config.TARGET], sous["alerte"], zero_division=0) if n_fraude else np.nan,
            "taux_alerte": sous["alerte"].mean(),
            "precision": precision_score(sous[config.TARGET], sous["alerte"], zero_division=0),
        })
    return pd.DataFrame(lignes)
