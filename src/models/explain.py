"""Explicabilité : importance globale et justification d'une alerte."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def valeurs_shap(modele, X: pd.DataFrame, n: int = 3_000, graine: int = 0):
    """Valeurs SHAP sur un échantillon enrichi en fraudes, pour que les cas
    rares soient bien représentés dans les graphiques."""
    explainer = shap.TreeExplainer(modele)
    ech = X.sample(min(n, len(X)), random_state=graine)
    return explainer, ech, explainer(ech)


def importance_globale(sv, top: int = 15) -> pd.DataFrame:
    vals = np.abs(sv.values).mean(axis=0)
    return (pd.DataFrame({"variable": sv.feature_names, "shap_moyen_abs": vals})
            .sort_values("shap_moyen_abs", ascending=False).head(top).reset_index(drop=True))


def raisons_alerte(explainer, ligne: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Les cinq variables qui ont le plus poussé le score d'une opération.

    C'est ce que l'analyste fraude lit pour décider, et ce que l'auditeur ou le
    superviseur demandera pour vérifier qu'une décision est motivée.
    """
    sv = explainer(ligne)
    d = pd.DataFrame({"variable": sv.feature_names, "valeur": ligne.iloc[0].to_numpy(),
                      "contribution_shap": sv.values[0]})
    return d.reindex(d["contribution_shap"].abs().sort_values(ascending=False).index).head(top)


def figure_resume(sv, chemin, max_display: int = 15) -> None:
    plt.figure()
    shap.plots.beeswarm(sv, max_display=max_display, show=False)
    plt.title("Contribution des variables au score de fraude (SHAP)")
    plt.tight_layout()
    plt.savefig(chemin, dpi=130, bbox_inches="tight")
    plt.close()
