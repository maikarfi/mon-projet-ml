"""Statistique inférentielle : tests, modèle économétrique, dérive."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def test_montants(df: pd.DataFrame) -> dict:
    """Les montants frauduleux sont-ils plus élevés ? Test de Mann-Whitney.

    Les montants suivent une loi très asymétrique : on évite le test t, qui
    suppose la normalité, au profit d'un test non paramétrique sur les rangs.
    """
    f = df.loc[df["is_fraud"] == 1, "amount_xof"]
    l = df.loc[df["is_fraud"] == 0, "amount_xof"]
    u, p = stats.mannwhitneyu(f, l, alternative="greater")
    shapiro_p = stats.shapiro(np.log1p(l.sample(2_000, random_state=0))).pvalue
    return {"U": float(u), "p_valeur": float(p),
            "mediane_fraude": float(f.median()), "mediane_legitime": float(l.median()),
            "effet_r_rang_biserial": float(2 * u / (len(f) * len(l)) - 1),
            "shapiro_log_montant_p": float(shapiro_p)}


def test_independance(df: pd.DataFrame, col: str) -> dict:
    """Khi-deux d'indépendance et V de Cramér entre une variable et la fraude."""
    table = pd.crosstab(df[col], df["is_fraud"])
    chi2, p, ddl, _ = stats.chi2_contingency(table)
    v = np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))
    return {"variable": col, "chi2": float(chi2), "ddl": int(ddl), "p_valeur": float(p), "V_Cramer": float(v)}


def logit_econometrique(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Régression logistique au sens économétrique : rapports de cotes et IC.

    C'est la lecture attendue dans un mémoire de gestion : chaque coefficient
    s'interprète « toutes choses égales par ailleurs ».
    """
    X = sm.add_constant(df[variables].astype(float))
    modele = sm.Logit(df["is_fraud"], X).fit(disp=False, maxiter=200)
    ic = modele.conf_int()
    res = pd.DataFrame({
        "coefficient": modele.params, "p_valeur": modele.pvalues,
        "rapport_de_cotes": np.exp(modele.params),
        "RC_ic_bas": np.exp(ic[0]), "RC_ic_haut": np.exp(ic[1]),
    })
    res.attrs["pseudo_R2"] = modele.prsquared
    res.attrs["AIC"] = modele.aic
    return res


def psi(attendu: pd.Series, observe: pd.Series, n_classes: int = 10) -> float:
    """Population Stability Index : mesure de dérive entre deux périodes.

    Repères usuels en risque de crédit : < 0,1 stable ; 0,1 à 0,25 à surveiller ;
    > 0,25 dérive importante.
    """
    bornes = np.unique(np.quantile(attendu.dropna(), np.linspace(0, 1, n_classes + 1)))
    if len(bornes) < 3:
        return 0.0
    a = np.histogram(attendu, bornes)[0] / len(attendu)
    o = np.histogram(observe.clip(bornes[0], bornes[-1]), bornes)[0] / len(observe)
    a, o = np.clip(a, 1e-6, None), np.clip(o, 1e-6, None)
    return float(np.sum((o - a) * np.log(o / a)))
