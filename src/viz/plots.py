"""Graphiques d'exploration et de résultats (matplotlib, seaborn, plotly, networkx)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"LEGITIME": "#4C72B0", "ATO_SIM_SWAP": "#C44E52", "INGENIERIE_SOCIALE": "#DD8452",
           "STRUCTURATION": "#8172B3", "RETRAIT_MULE": "#937860"}


def _sauver(fig, chemin: Path | None):
    fig.tight_layout()
    if chemin is not None:
        fig.savefig(chemin, dpi=130, bbox_inches="tight")
    return fig


def taux_fraude_par(df: pd.DataFrame, col: str, chemin=None):
    t = df.groupby(col)["is_fraud"].agg(["mean", "size"]).sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=t.index, y=t["mean"] * 100, ax=ax, color="#4C72B0")
    ax.set_ylabel("Taux de fraude (%)")
    ax.set_xlabel("")
    ax.set_title(f"Taux de fraude par {col}")
    for i, (m, n) in enumerate(zip(t["mean"], t["size"])):
        ax.text(i, m * 100, f"{m:.2%}\nn={n:,}", ha="center", va="bottom", fontsize=8)
    ax.tick_params(axis="x", rotation=30)
    return _sauver(fig, chemin)


def distribution_montants(df: pd.DataFrame, chemin=None):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ordre = ["LEGITIME", "ATO_SIM_SWAP", "INGENIERIE_SOCIALE", "RETRAIT_MULE", "STRUCTURATION"]
    d = df.assign(log10_montant=np.log10(df["amount_xof"].clip(lower=1)))
    sns.violinplot(data=d, y="fraud_scenario", x="log10_montant", order=ordre, hue="fraud_scenario",
                   palette=PALETTE, cut=0, inner="quartile", density_norm="width", legend=False, ax=ax)
    ax.axvline(np.log10(200_000), ls="--", c="grey")
    ax.text(np.log10(200_000), -0.45, " plafond KYC 1", color="grey")
    ax.set_xticks(range(2, 8))
    ax.set_xticklabels(["100", "1 k", "10 k", "100 k", "1 M", "10 M"])
    ax.set_xlabel("Montant (XOF, échelle log)")
    ax.set_ylabel("")
    ax.set_title("Distribution des montants par scénario")
    return _sauver(fig, chemin)


def carte_horaire(df: pd.DataFrame, chemin=None):
    jours = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]
    t = (df.assign(h=df["timestamp"].dt.hour, j=df["timestamp"].dt.dayofweek)
         .pivot_table(index="j", columns="h", values="is_fraud", aggfunc="mean") * 100)
    t.index = jours
    fig, ax = plt.subplots(figsize=(12, 3.8))
    sns.heatmap(t, cmap="Reds", ax=ax, cbar_kws={"label": "% fraude"})
    ax.set_xlabel("Heure")
    ax.set_ylabel("")
    ax.set_title("Taux de fraude par jour et par heure")
    return _sauver(fig, chemin)


def correlations(df: pd.DataFrame, colonnes: list[str], chemin=None):
    c = df[colonnes + ["is_fraud"]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    masque = np.triu(np.ones_like(c, dtype=bool))
    sns.heatmap(c, mask=masque, cmap="vlag", center=0, ax=ax, cbar_kws={"label": "rho de Spearman"},
                xticklabels=True, yticklabels=True)
    ax.set_title("Corrélations de rang entre variables")
    ax.tick_params(labelsize=7)
    return _sauver(fig, chemin)


def reseau_mules(df: pd.DataFrame, chemin=None, max_aretes: int = 400):
    """Graphe des transferts frauduleux : on voit les comptes collecteurs."""
    f = df[(df["is_fraud"] == 1) & (df["receiver_type"] == "CLIENT")].head(max_aretes)
    G = nx.from_pandas_edgelist(f, "sender_id", "receiver_id", create_using=nx.DiGraph)
    deg = dict(G.in_degree())
    fig, ax = plt.subplots(figsize=(9, 9))
    pos = nx.spring_layout(G, seed=3, k=0.15)
    tailles = [20 + 40 * deg.get(n, 0) for n in G.nodes]
    couleurs = ["#C44E52" if deg.get(n, 0) >= 3 else "#4C72B0" for n in G.nodes]
    nx.draw_networkx(G, pos, ax=ax, node_size=tailles, node_color=couleurs, with_labels=False,
                     arrows=False, width=0.4, alpha=0.8)
    ax.set_title("Transferts frauduleux : victimes (bleu) et comptes collecteurs (rouge)")
    ax.axis("off")
    return _sauver(fig, chemin)


def serie_journaliere_html(df: pd.DataFrame, chemin: Path):
    d = df.assign(montant_fraude=df["amount_xof"] * df["is_fraud"])
    j = (d.set_index("timestamp").resample("D")
         .agg(operations=("amount_xof", "size"), fraudes=("is_fraud", "sum"),
              montant_fraude=("montant_fraude", "sum"))
         .reset_index())
    fig = px.bar(j, x="timestamp", y="fraudes", hover_data=["operations", "montant_fraude"],
                 title="Fraudes par jour (survoler pour le détail)")
    fig.write_html(chemin, include_plotlyjs="cdn")
    return j


def courbes_pr(resultats: dict[str, tuple], chemin=None, base: float | None = None):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for nom, (y, s) in resultats.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=nom, lw=1.6)
    if base is not None:
        ax.axhline(base, ls=":", c="grey", label=f"hasard ({base:.2%})")
    ax.set_xlabel("Rappel (part des fraudes détectées)")
    ax.set_ylabel("Précision (part des alertes justifiées)")
    ax.set_title("Courbes précision-rappel, période de validation")
    ax.legend(fontsize=8, loc="upper right")
    return _sauver(fig, chemin)


def courbe_cout(table: pd.DataFrame, seuil_opt: float, chemin=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(table["seuil"], table["cout_total_xof"] / 1e6, label="Coût total")
    ax.plot(table["seuil"], table["perte_fraude_xof"] / 1e6, ls="--", label="Fraudes non arrêtées")
    ax.plot(table["seuil"], table["cout_revue_xof"] / 1e6, ls=":", label="Traitement des alertes")
    ax.axvline(seuil_opt, c="k", lw=0.8)
    ax.text(seuil_opt, ax.get_ylim()[1] * 0.92, f" seuil optimal {seuil_opt:.2f}")
    ax.set_xlabel("Seuil de score")
    ax.set_ylabel("Millions de XOF")
    ax.set_title("Coût de la décision selon le seuil (validation)")
    ax.legend()
    return _sauver(fig, chemin)


def matrice_confusion(y, pred, chemin=None):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Légitime", "Fraude"],
                                            cmap="Blues", values_format=",", ax=ax, colorbar=False)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Réalité")
    ax.grid(False)
    ax.set_title("Matrice de confusion, période de test")
    return _sauver(fig, chemin)


def calibration(y, score, chemin=None):
    fr, mp = calibration_curve(y, score, n_bins=10, strategy="uniform")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls=":", c="grey")
    ax.plot(mp, fr, marker="o")
    ax.set_xlabel("Probabilité prédite")
    ax.set_ylabel("Fréquence observée de fraude")
    ax.set_title("Calibration du score")
    return _sauver(fig, chemin)


def rappel_par_scenario(df: pd.DataFrame, alerte: np.ndarray, regles: np.ndarray, chemin=None):
    d = df.assign(modele=alerte, regles=regles)
    d = d[d["is_fraud"] == 1].groupby("fraud_scenario")[["regles", "modele"]].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    d.rename(columns={"regles": "Règles actuelles", "modele": "Modèle"}).plot.bar(ax=ax)
    ax.set_ylabel("Rappel (%)")
    ax.set_xlabel("")
    ax.set_title("Part des fraudes détectées par scénario, période de test")
    ax.tick_params(axis="x", rotation=20)
    return _sauver(fig, chemin)
