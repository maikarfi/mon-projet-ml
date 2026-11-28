"""Ingénierie des variables, sans fuite d'information.

Règle d'or : une variable calculée pour l'opération t ne doit utiliser que des
informations disponibles avant t. Toutes les agrégations par compte sont donc
faites sur des fenêtres glissantes qui excluent l'opération courante, ou sur
des cumuls décalés d'un rang.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from src.data.generate_dataset import PLAFOND_KYC

DEBITS = ["CASH_OUT", "TRANSFERT_P2P", "PAIEMENT_MARCHAND",
          "PAIEMENT_FACTURE", "ACHAT_CREDIT", "VIREMENT_INTEROP"]

CATEGORIELLES = ["tx_type", "channel", "sender_country", "sender_issuer_type", "receiver_type"]


def _fenetre(df: pd.DataFrame, cle: str, col: str, duree: str, agg: str) -> np.ndarray:
    """Agrégat glissant par compte sur `duree`, opération courante exclue."""
    # On trie explicitement par compte puis par date, et l'on garde la position
    # d'origine de chaque ligne. Se fier à l'ordre implicite des groupes de
    # pandas produit un décalage silencieux : le test anti-fuite l'a détecté.
    tri = df[[cle, "timestamp", col]].assign(_pos=np.arange(len(df)))
    tri = tri.sort_values([cle, "timestamp", "_pos"], kind="stable")
    vals = (tri.set_index("timestamp").groupby(cle, sort=False)[col]
            .rolling(duree, closed="left").agg(agg).to_numpy())
    out = np.empty(len(df))
    out[tri["_pos"].to_numpy()] = vals
    return np.nan_to_num(out, nan=0.0)


def variables_temporelles(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_night"] = df["hour"].between(0, 5).astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def variables_montant(df: pd.DataFrame) -> pd.DataFrame:
    df["log_amount"] = np.log1p(df["amount_xof"])
    est_debit = df["tx_type"].isin(DEBITS)
    df["amount_to_balance"] = np.where(est_debit, df["amount_xof"] / (df["old_balance_sender"] + 1), 0.0)
    df["empties_account"] = (est_debit & (df["amount_to_balance"] > 0.9)).astype(int)
    plafond = df["sender_kyc_level"].map(PLAFOND_KYC)
    df["amount_to_kyc_cap"] = df["amount_xof"] / plafond
    df["near_kyc_cap"] = df["amount_to_kyc_cap"].between(0.85, 0.999).astype(int)
    df["round_amount"] = (df["amount_xof"] % 5_000 == 0).astype(int)
    return df


def variables_emetteur(df: pd.DataFrame) -> pd.DataFrame:
    """Comportement passé du compte qui initie l'opération."""
    g = df.groupby("sender_id", sort=False)
    df["sender_n_prev"] = g.cumcount()
    df["sender_n_1h"] = _fenetre(df, "sender_id", "amount_xof", "1h", "count")
    df["sender_n_24h"] = _fenetre(df, "sender_id", "amount_xof", "24h", "count")
    df["sender_sum_24h"] = _fenetre(df, "sender_id", "amount_xof", "24h", "sum")
    df["sender_near_cap_24h"] = _fenetre(df, "sender_id", "near_kyc_cap", "24h", "sum")

    moyenne_passee = g["amount_xof"].transform(lambda s: s.shift().expanding().mean())
    df["amount_vs_sender_mean"] = (df["amount_xof"] / moyenne_passee).fillna(1.0)
    ecart = g["timestamp"].diff().dt.total_seconds() / 60
    df["minutes_since_prev_tx"] = ecart.fillna(60 * 24 * 30).clip(upper=60 * 24 * 30)

    a_historique = df["sender_n_prev"] > 0
    premier_appareil = df.groupby(["sender_id", "device_id"], sort=False).cumcount() == 0
    df["is_new_device"] = (premier_appareil & a_historique & (df["device_id"] != "INCONNU")).astype(int)
    # Ancienneté de l'appareil pour ce compte : un téléphone apparu il y a
    # moins d'une heure reste suspect pour toutes les opérations de la rafale.
    premiere_vue = df.groupby(["sender_id", "device_id"], sort=False)["timestamp"].transform("min")
    anciennete_app = (df["timestamp"] - premiere_vue).dt.total_seconds() / 60
    df["device_recent_1d"] = ((anciennete_app < 1440) & a_historique
                              & (df.groupby("sender_id")["timestamp"].transform("min") < premiere_vue)
                              ).astype(int)
    premier_dest = df.groupby(["sender_id", "receiver_id"], sort=False).cumcount() == 0
    df["is_new_receiver"] = (premier_dest & a_historique & (df["receiver_type"] == "CLIENT")).astype(int)
    df["is_young_account"] = (df["sender_account_age_days"] < 30).astype(int)

    df["sim_swap_known"] = df["days_since_sim_swap"].notna().astype(int)
    df["sim_swap_lt_2d"] = (df["days_since_sim_swap"] < 2).astype(int)
    df["days_since_sim_swap_f"] = df["days_since_sim_swap"].fillna(365.0)
    return df


def variables_destinataire(df: pd.DataFrame) -> pd.DataFrame:
    """Profil du compte bénéficiaire : les mules reçoivent de nombreux inconnus."""
    est_client = df["receiver_type"] == "CLIENT"
    paires = df.loc[est_client, ["receiver_id", "sender_id"]]
    nouvelle_paire = ~paires.duplicated()
    distincts = nouvelle_paire.groupby(paires["receiver_id"]).cumsum() - nouvelle_paire
    df["receiver_distinct_senders_prev"] = 0
    df.loc[est_client, "receiver_distinct_senders_prev"] = distincts.to_numpy()
    df["receiver_n_in_24h"] = 0.0
    sous = df.loc[est_client].copy()
    df.loc[est_client, "receiver_n_in_24h"] = _fenetre(sous, "receiver_id", "amount_xof", "24h", "count")
    df["receiver_young_account"] = (df["receiver_account_age_days"].fillna(9_999) < 30).astype(int)
    df["receiver_account_age_f"] = df["receiver_account_age_days"].fillna(-1)
    return df


def variables_mule(df: pd.DataFrame) -> pd.DataFrame:
    """Délai entre le dernier crédit reçu et un retrait : signature des mules."""
    credits = (df.loc[df["receiver_type"] == "CLIENT", ["receiver_id", "timestamp", "amount_xof"]]
               .rename(columns={"receiver_id": "sender_id", "timestamp": "t_credit",
                                "amount_xof": "dernier_credit"})
               .sort_values("t_credit"))
    gauche = df[["sender_id", "timestamp"]].reset_index().sort_values("timestamp")
    fus = pd.merge_asof(gauche, credits, left_on="timestamp", right_on="t_credit",
                        by="sender_id", allow_exact_matches=False, direction="backward")
    fus = fus.set_index("index").reindex(df.index)
    minutes = (fus["timestamp"] - fus["t_credit"]).dt.total_seconds() / 60
    df["minutes_since_last_credit"] = minutes.fillna(60 * 24 * 60).clip(upper=60 * 24 * 60)
    df["cashout_after_credit_1h"] = ((df["tx_type"] == "CASH_OUT")
                                     & (df["minutes_since_last_credit"] < 360)).astype(int)
    return df


def variables_graphe(df: pd.DataFrame, fin_apprentissage: str) -> pd.DataFrame:
    """Mesures de réseau calculées sur la seule période d'apprentissage.

    Le graphe orienté relie les comptes clients qui se transfèrent de l'argent.
    Il est figé à la fin de la période d'apprentissage puis appliqué aux
    périodes de validation et de test, pour ne pas regarder l'avenir.
    """
    histo = df[(df["timestamp"] <= fin_apprentissage) & (df["receiver_type"] == "CLIENT")]
    G = nx.DiGraph()
    poids = histo.groupby(["sender_id", "receiver_id"])["amount_xof"].sum()
    G.add_weighted_edges_from((s, r, w) for (s, r), w in poids.items())
    pagerank = nx.pagerank(G, alpha=0.85, weight="weight", max_iter=200)
    entrant = dict(G.in_degree())
    sortant = dict(G.out_degree())
    df["receiver_in_degree_g"] = df["receiver_id"].map(entrant).fillna(0)
    df["receiver_pagerank_g"] = df["receiver_id"].map(pagerank).fillna(0) * 1e4
    df["sender_out_degree_g"] = df["sender_id"].map(sortant).fillna(0)
    df["receiver_in_out_ratio_g"] = (df["receiver_in_degree_g"]
                                     / (df["receiver_id"].map(sortant).fillna(0) + 1))
    return df


def construire(df: pd.DataFrame, fin_apprentissage: str) -> pd.DataFrame:
    """Enchaîne toutes les étapes. Le DataFrame doit être trié par date."""
    df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    for etape in (variables_temporelles, variables_montant, variables_emetteur,
                  variables_destinataire, variables_mule):
        df = etape(df)
    return variables_graphe(df, fin_apprentissage)


NUMERIQUES = [
    "log_amount", "amount_to_balance", "empties_account", "amount_to_kyc_cap", "near_kyc_cap",
    "round_amount", "sender_kyc_level", "sender_account_age_days", "is_young_account",
    "old_balance_sender", "is_interop", "is_cross_border", "distance_from_home_km",
    "hour", "day_of_week", "is_night", "is_weekend",
    "sender_n_prev", "sender_n_1h", "sender_n_24h", "sender_sum_24h", "sender_near_cap_24h",
    "amount_vs_sender_mean", "minutes_since_prev_tx", "is_new_device", "device_recent_1d", "is_new_receiver",
    "sim_swap_known", "sim_swap_lt_2d", "days_since_sim_swap_f",
    "receiver_distinct_senders_prev", "receiver_n_in_24h", "receiver_young_account",
    "receiver_account_age_f", "minutes_since_last_credit", "cashout_after_credit_1h",
    "receiver_in_degree_g", "receiver_pagerank_g", "sender_out_degree_g", "receiver_in_out_ratio_g",
    "device_missing", "account_age_missing", "distance_missing",
]
