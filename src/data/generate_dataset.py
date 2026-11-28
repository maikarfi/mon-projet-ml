"""Simulateur de transactions de paiement mobile et instantané dans l'UEMOA.

Le jeu de données s'inspire de la démarche PaySim (Lopez-Rojas et al., 2016),
simulateur de mobile money calibré sur un opérateur africain, et l'adapte au
contexte de l'Union : huit pays, franc CFA (XOF), émetteurs de monnaie
électronique, banques et IMF, virements interopérables de type PI-SPI.

Quatre scénarios de fraude sont injectés :

* ATO_SIM_SWAP : prise de contrôle de compte après échange de carte SIM,
  vidage du portefeuille vers des comptes mules, puis retrait chez un agent.
* INGENIERIE_SOCIALE : la victime envoie elle-même l'argent à l'escroc
  (faux dépôt, faux agent, faux lot) depuis son propre téléphone.
* STRUCTURATION : fractionnement de montants juste sous le plafond KYC pour
  éviter les règles (schtroumpfage, cas de blanchiment).
* RETRAIT_MULE : retraits rapides des fonds frauduleux par les mules.

Le générateur introduit aussi des défauts de qualité volontaires (valeurs
manquantes, doublons, codes pays mal saisis, montants nuls) pour l'exercice
de nettoyage.

Les plafonds KYC et les distributions sont illustratifs : ils ne reproduisent
aucun texte réglementaire ni aucune donnée réelle d'établissement.

Usage :
    python -m src.data.generate_dataset            # jeu complet
    python -m src.data.generate_dataset --n-clients 2000 --sortie test.csv
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config

PAYS = np.array(["SN", "CI", "ML", "BF", "NE", "BJ", "TG", "GW"])
POIDS_PAYS = np.array([0.22, 0.30, 0.12, 0.10, 0.07, 0.08, 0.08, 0.03])

TYPES = np.array(
    ["CASH_IN", "CASH_OUT", "TRANSFERT_P2P", "PAIEMENT_MARCHAND",
     "PAIEMENT_FACTURE", "ACHAT_CREDIT", "VIREMENT_INTEROP"]
)
POIDS_TYPES = np.array([0.18, 0.15, 0.25, 0.20, 0.07, 0.10, 0.05])
# Montant médian (XOF) et dispersion log-normale par type d'opération.
MEDIANE_MONTANT = {
    "CASH_IN": 15_000, "CASH_OUT": 12_000, "TRANSFERT_P2P": 8_000,
    "PAIEMENT_MARCHAND": 5_000, "PAIEMENT_FACTURE": 12_000,
    "ACHAT_CREDIT": 1_000, "VIREMENT_INTEROP": 50_000,
}
SIGMA_MONTANT = {
    "CASH_IN": 1.0, "CASH_OUT": 1.0, "TRANSFERT_P2P": 1.1,
    "PAIEMENT_MARCHAND": 0.9, "PAIEMENT_FACTURE": 0.7,
    "ACHAT_CREDIT": 0.8, "VIREMENT_INTEROP": 1.2,
}
# Plafonds par opération selon le niveau KYC (valeurs illustratives).
PLAFOND_KYC = {1: 200_000, 2: 2_000_000, 3: 10_000_000}
DEBITS = {"CASH_OUT", "TRANSFERT_P2P", "PAIEMENT_MARCHAND",
          "PAIEMENT_FACTURE", "ACHAT_CREDIT", "VIREMENT_INTEROP"}

# Profil horaire d'activité légitime (heures 0 à 23).
POIDS_HEURES = np.array(
    [0.4, 0.2, 0.15, 0.15, 0.3, 0.8, 2.0, 3.5, 5.0, 6.0, 6.5, 6.5,
     7.0, 6.5, 6.0, 6.0, 6.5, 7.0, 7.5, 7.0, 5.5, 4.0, 2.5, 1.2]
)
POIDS_HEURES = POIDS_HEURES / POIDS_HEURES.sum()

DEBUT = pd.Timestamp("2026-01-01")
NB_JOURS = 59  # 1er janvier au 28 février 2026


@dataclass
class Parametres:
    n_clients: int = 20_000
    n_marchands: int = 1_500
    n_agents: int = 600
    n_facturiers: int = 30
    n_ato: int = 220
    n_ingenierie: int = 320
    n_structuration: int = 70
    n_escrocs: int = 45
    graine: int = config.SEED


def _clients(p: Parametres, rng: np.random.Generator) -> pd.DataFrame:
    n = p.n_clients
    kyc = rng.choice([1, 2, 3], size=n, p=[0.55, 0.35, 0.10])
    solde_median = np.select([kyc == 1, kyc == 2], [25_000, 80_000], 300_000)
    return pd.DataFrame({
        "client_id": [f"C{i:06d}" for i in range(n)],
        "pays": rng.choice(PAYS, size=n, p=POIDS_PAYS),
        "kyc": kyc,
        "emetteur": rng.choice(["EME", "BANQUE", "IMF"], size=n, p=[0.70, 0.22, 0.08]),
        "anciennete_j": np.where(rng.random(n) < 0.10, rng.integers(-50, 30, size=n),
                                 np.minimum(rng.lognormal(6.0, 0.9, size=n), 3_650).astype(int) + 30),
        "solde": rng.lognormal(np.log(solde_median), 0.9).round(0),
        "taux_jour": rng.gamma(1.2, 0.2, size=n),
        "appareil": [f"D{i:07d}" for i in range(n)],
        # Petits commerçants : dépôts fréquents proches du plafond, en toute légalité.
        "commercant": (kyc == 1) & (rng.random(n) < 0.04),
        # Changement de téléphone (et souvent de SIM) en cours de période.
        "date_chgt_tel": pd.Series(np.where(rng.random(n) < 0.04,
                                            rng.integers(0, NB_JOURS, size=n), -1)),
    })


def _horodatage(rng: np.random.Generator, n: int, heures=None) -> pd.Series:
    jours = rng.integers(0, NB_JOURS, size=n)
    h = rng.choice(24, size=n, p=POIDS_HEURES) if heures is None else heures
    minutes = rng.integers(0, 60, size=n)
    secondes = rng.integers(0, 60, size=n)
    return (DEBUT + pd.to_timedelta(jours, "D") + pd.to_timedelta(h, "h")
            + pd.to_timedelta(minutes, "m") + pd.to_timedelta(secondes, "s"))


def _transactions_legitimes(cl: pd.DataFrame, p: Parametres,
                            rng: np.random.Generator) -> pd.DataFrame:
    nb = rng.poisson(cl["taux_jour"].to_numpy() * NB_JOURS)
    idx = np.repeat(np.arange(len(cl)), nb)
    n = len(idx)
    types = rng.choice(TYPES, size=n, p=POIDS_TYPES)
    med = np.array([MEDIANE_MONTANT[t] for t in types])
    sig = np.array([SIGMA_MONTANT[t] for t in types])
    montant = rng.lognormal(np.log(med), sig)
    plafond = cl["kyc"].map(PLAFOND_KYC).to_numpy()[idx]
    montant = np.minimum(montant, plafond * rng.uniform(0.3, 1.0, size=n))
    montant = np.round(montant / 25) * 25  # montants arrondis comme en pratique
    montant = np.maximum(montant, 100)

    pays = cl["pays"].to_numpy()[idx]
    # Contacts habituels : chaque client échange surtout avec 6 autres.
    contacts = rng.integers(0, len(cl), size=(len(cl), 6))
    dest_client = contacts[idx, rng.integers(0, 6, size=n)]
    dest = np.empty(n, dtype=object)
    type_dest = np.empty(n, dtype=object)

    m_p2p = np.isin(types, ["TRANSFERT_P2P", "VIREMENT_INTEROP"])
    dest[m_p2p] = cl["client_id"].to_numpy()[dest_client[m_p2p]]
    type_dest[m_p2p] = "CLIENT"
    m_cash = np.isin(types, ["CASH_IN", "CASH_OUT"])
    dest[m_cash] = [f"A{i:04d}" for i in rng.integers(0, p.n_agents, m_cash.sum())]
    type_dest[m_cash] = "AGENT"
    m_mar = types == "PAIEMENT_MARCHAND"
    dest[m_mar] = [f"M{i:05d}" for i in rng.integers(0, p.n_marchands, m_mar.sum())]
    type_dest[m_mar] = "MARCHAND"
    m_fac = types == "PAIEMENT_FACTURE"
    dest[m_fac] = [f"B{i:03d}" for i in rng.integers(0, p.n_facturiers, m_fac.sum())]
    type_dest[m_fac] = "FACTURIER"
    m_cr = types == "ACHAT_CREDIT"
    dest[m_cr] = "TELCO"
    type_dest[m_cr] = "OPERATEUR"

    canal = np.where(m_cash, "AGENT",
                     rng.choice(["APP", "USSD", "WEB"], size=n, p=[0.50, 0.44, 0.06]))
    # 2 % des opérations légitimes se font depuis un nouveau téléphone.
    appareil = cl["appareil"].to_numpy()[idx].astype(object)
    nouveau = rng.random(n) < 0.02
    appareil[nouveau] = [f"D{9_000_000 + i:07d}" for i in rng.integers(0, 900_000, nouveau.sum())]

    ts = _horodatage(rng, n)
    # Commerçants : 40 % de leurs dépôts et transferts frôlent le plafond KYC 1.
    com = cl["commercant"].to_numpy()[idx] & np.isin(types, ["CASH_IN", "TRANSFERT_P2P"]) & (rng.random(n) < 0.4)
    montant[com] = np.round(rng.uniform(150_000, 199_900, com.sum()) / 25) * 25
    # Gros paiement ponctuel à un inconnu (loyer, scolarité, achat) : ressemble à une escroquerie.
    gros = m_p2p & (rng.random(n) < 0.012)
    dest[gros] = cl["client_id"].to_numpy()[rng.integers(0, len(cl), gros.sum())]
    montant[gros] = np.minimum(montant[gros] * rng.uniform(5, 15, gros.sum()), plafond[gros] * 0.98)
    # Retrait qui vide le portefeuille : fréquent et légitime (montant en fraction du solde).
    vide = (types == "CASH_OUT") & (rng.random(n) < 0.25)
    montant = montant.astype(float)
    montant[vide] = -rng.uniform(0.9, 1.0, vide.sum())
    # Nouveau téléphone après la date de changement.
    chgt = cl["date_chgt_tel"].to_numpy()[idx]
    apres = (chgt >= 0) & (ts.to_numpy() >= (DEBUT + pd.to_timedelta(np.maximum(chgt, 0), "D")).to_numpy())
    appareil[apres] = np.array([f"DN{i:07d}" for i in idx[apres]], dtype=object)

    legit = pd.DataFrame({
        "timestamp": ts,
        "tx_type": types,
        "channel": canal,
        "amount_xof": montant,
        "sender_id": cl["client_id"].to_numpy()[idx],
        "receiver_id": dest,
        "receiver_type": type_dest,
        "device_id": appareil,
        # 3 % des opérations sont faites en déplacement (voyage, transhumance, marché).
        "distance_from_home_km": np.round(np.where(rng.random(n) < 0.03,
                                                   rng.lognormal(np.log(150), 0.9, size=n),
                                                   rng.exponential(3.0, size=n)), 1),
        "fraud_scenario": "LEGITIME",
        "sender_country": pays,
    })
    # Pas d'opération avant l'ouverture du compte.
    ouverture = DEBUT - pd.to_timedelta(cl.set_index("client_id")["anciennete_j"], "D")
    legit = legit[legit["timestamp"] >= legit["sender_id"].map(ouverture)]

    # Transfert familial puis retrait rapide chez un agent : schéma courant et légitime.
    recus = legit[(legit["receiver_type"] == "CLIENT")].sample(frac=0.35, random_state=p.graine)
    info = cl.set_index("client_id")
    retraits = pd.DataFrame({
        "timestamp": recus["timestamp"].to_numpy() + pd.to_timedelta(rng.uniform(10, 480, len(recus)), "m"),
        "tx_type": "CASH_OUT", "channel": "AGENT",
        "amount_xof": -rng.uniform(0.5, 1.0, len(recus)),
        "sender_id": recus["receiver_id"].to_numpy(),
        "receiver_id": [f"A{i:04d}" for i in rng.integers(0, p.n_agents, len(recus))],
        "receiver_type": "AGENT",
        "device_id": recus["receiver_id"].map(info["appareil"]).to_numpy(),
        "distance_from_home_km": np.round(rng.exponential(3.0, len(recus)), 1),
        "fraud_scenario": "LEGITIME", "sender_country": recus["receiver_id"].map(info["pays"]).to_numpy(),
    })
    return pd.concat([legit, retraits], ignore_index=True)


def _fraudes(cl: pd.DataFrame, p: Parametres,
             rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Injecte les épisodes de fraude. Renvoie les opérations, les comptes
    mules ou escrocs créés, et les dates de changement de SIM."""
    lignes: list[dict] = []
    sim_swaps: dict[str, pd.Timestamp] = {}
    nouveaux_comptes = []

    def nouveau_compte(prefixe: str, pays: str) -> str:
        cid = f"{prefixe}{len(nouveaux_comptes):05d}"
        nouveaux_comptes.append({
            "client_id": cid, "pays": pays, "kyc": 1, "emetteur": "EME",
            "anciennete_j": int(rng.integers(1, 25)), "solde": float(rng.integers(0, 3_000)),
            "taux_jour": 0.0, "appareil": f"DX{len(nouveaux_comptes):06d}",
        })
        return cid

    # Comptes mules et escrocs : récents, KYC minimal.
    recrues = cl[cl["kyc"] == 1].sample(60 + p.n_escrocs // 3, random_state=p.graine + 5)
    mules = ([nouveau_compte("X", rng.choice(PAYS, p=POIDS_PAYS)) for _ in range(60)]
             + recrues["client_id"].iloc[:60].tolist())
    escrocs = ([nouveau_compte("X", rng.choice(PAYS, p=POIDS_PAYS))
                for _ in range(p.n_escrocs - p.n_escrocs // 3)]
               + recrues["client_id"].iloc[60:].tolist())
    app_mule = {m["client_id"]: m["appareil"] for m in nouveaux_comptes}
    app_mule.update(dict(zip(recrues["client_id"], recrues["appareil"])))

    # 1. Prise de contrôle après échange de SIM.
    victimes = cl[cl["kyc"] >= 2].sample(p.n_ato, random_state=p.graine)
    for _, v in victimes.iterrows():
        t0 = DEBUT + pd.Timedelta(days=int(rng.integers(3, NB_JOURS - 1)),
                                  hours=int(rng.choice(24, p=np.r_[np.full(6, 2.0), np.ones(18)] / 30)),
                                  minutes=int(rng.integers(0, 60)))
        sim_swaps[v["client_id"]] = t0 - pd.Timedelta(hours=float(rng.uniform(1, 30)))
        appareil = f"DF{rng.integers(0, 10**6):06d}"
        k = int(rng.integers(2, 6))
        part = rng.dirichlet(np.ones(k)) * rng.uniform(0.6, 1.0)
        cibles = rng.choice(mules, size=k)
        for j in range(k):
            t = t0 + pd.Timedelta(minutes=float(rng.uniform(1, 25)) * (j + 1))
            lignes.append({
                "timestamp": t, "tx_type": rng.choice(["TRANSFERT_P2P", "VIREMENT_INTEROP"], p=[0.6, 0.4]),
                "channel": "APP", "amount_xof": -part[j],  # fraction du solde, résolue plus tard
                "sender_id": v["client_id"], "receiver_id": cibles[j], "receiver_type": "CLIENT",
                "device_id": appareil,
                # Le fraudeur opère souvent depuis la même ville que sa victime.
                "distance_from_home_km": round(float(rng.uniform(20, 900) if rng.random() < 0.5
                                                     else rng.exponential(5)), 1),
                "fraud_scenario": "ATO_SIM_SWAP", "sender_country": v["pays"],
            })
            # La mule retire l'argent chez un agent dans les heures qui suivent.
            lignes.append({
                "timestamp": t + pd.Timedelta(minutes=float(rng.uniform(15, 300))),
                "tx_type": "CASH_OUT", "channel": "AGENT", "amount_xof": np.nan,
                "sender_id": cibles[j], "receiver_id": f"A{rng.integers(0, p.n_agents):04d}",
                "receiver_type": "AGENT", "device_id": app_mule[cibles[j]],
                "distance_from_home_km": round(float(rng.exponential(4)), 1),
                "fraud_scenario": "RETRAIT_MULE", "sender_country": "?",
            })

    # 2. Ingénierie sociale : la victime paie elle-même, depuis son téléphone.
    victimes = cl.sample(p.n_ingenierie, random_state=p.graine + 1)
    for _, v in victimes.iterrows():
        t0 = _horodatage(rng, 1)[0]
        esc = rng.choice(escrocs)
        for j in range(int(rng.choice([1, 1, 2]))):
            lignes.append({
                "timestamp": t0 + pd.Timedelta(minutes=12 * j),
                "tx_type": rng.choice(["TRANSFERT_P2P", "VIREMENT_INTEROP"], p=[0.75, 0.25]),
                "channel": rng.choice(["APP", "USSD"]), "amount_xof": -float(rng.uniform(0.3, 0.9)),
                "sender_id": v["client_id"], "receiver_id": esc, "receiver_type": "CLIENT",
                "device_id": v["appareil"], "distance_from_home_km": round(float(rng.exponential(3)), 1),
                "fraud_scenario": "INGENIERIE_SOCIALE", "sender_country": v["pays"],
            })
        if rng.random() < 0.7:
            lignes.append({
                "timestamp": t0 + pd.Timedelta(minutes=float(rng.uniform(30, 600))),
                "tx_type": "CASH_OUT", "channel": "AGENT", "amount_xof": np.nan,
                "sender_id": esc, "receiver_id": f"A{rng.integers(0, p.n_agents):04d}",
                "receiver_type": "AGENT", "device_id": app_mule[esc],
                "distance_from_home_km": round(float(rng.exponential(4)), 1),
                "fraud_scenario": "RETRAIT_MULE", "sender_country": "?",
            })

    # 3. Structuration : dépôts fractionnés juste sous le plafond KYC 1.
    for _ in range(p.n_structuration):
        compte = nouveau_compte("X", rng.choice(PAYS, p=POIDS_PAYS))
        t0 = _horodatage(rng, 1)[0]
        for j in range(int(rng.integers(6, 16))):
            lignes.append({
                "timestamp": t0 + pd.Timedelta(minutes=float(rng.uniform(10, 120)) * j),
                "tx_type": "CASH_IN", "channel": "AGENT",
                "amount_xof": float(np.round(rng.uniform(170_000, 199_500) / 25) * 25),
                "sender_id": compte, "receiver_id": f"A{rng.integers(0, p.n_agents):04d}",
                "receiver_type": "AGENT", "device_id": f"DX{rng.integers(0, 10**6):06d}",
                "distance_from_home_km": round(float(rng.uniform(0, 40)), 1),
                "fraud_scenario": "STRUCTURATION", "sender_country": "?",
            })
        app_mule[compte] = nouveaux_comptes[-1]["appareil"]

    return pd.DataFrame(lignes), pd.DataFrame(nouveaux_comptes), sim_swaps


def _soldes(df: pd.DataFrame, comptes: pd.DataFrame) -> pd.DataFrame:
    """Rejoue les opérations dans l'ordre chronologique pour tenir les soldes.

    Les montants de fraude exprimés en fraction (négatifs) sont convertis en
    XOF à partir du solde réel de la victime au moment de l'attaque, et les
    retraits de mules reprennent le solde disponible de la mule.
    """
    solde = dict(zip(comptes["client_id"], comptes["solde"].astype(float)))
    n = len(df)
    montant = df["amount_xof"].to_numpy(dtype=float).copy()
    types = df["tx_type"].to_numpy()
    snd = df["sender_id"].to_numpy()
    rcv = df["receiver_id"].to_numpy()
    rtype = df["receiver_type"].to_numpy()
    scen = df["fraud_scenario"].to_numpy()
    old_s = np.empty(n); new_s = np.empty(n)
    old_r = np.full(n, np.nan); new_r = np.full(n, np.nan)
    rng = np.random.default_rng(config.SEED)

    for i in range(n):
        s = snd[i]
        b = solde.get(s, 0.0)
        a = montant[i]
        if np.isnan(a):                      # retrait de mule : tout le solde
            a = np.floor(b * rng.uniform(0.85, 1.0) / 25) * 25
        elif a < 0:                          # fraction du solde de la victime
            a = np.floor(b * -a / 25) * 25
        if types[i] in DEBITS:
            if a > b:
                if scen[i] == "LEGITIME":
                    # Approvisionnement non observé (virement de salaire, compte
                    # bancaire lié) : le client a été crédité entre deux opérations.
                    b = b + a * rng.uniform(1.0, 3.0)
                else:                        # pas de découvert pour le fraudeur
                    a = np.floor(b / 25) * 25
            nb = b - a
        else:
            nb = b + a
        a = max(a, 0.0)
        old_s[i], new_s[i], montant[i] = b, nb, a
        solde[s] = nb
        if rtype[i] == "CLIENT":
            br = solde.get(rcv[i], 0.0)
            old_r[i], new_r[i] = br, br + a
            solde[rcv[i]] = br + a

    df = df.copy()
    df["amount_xof"] = montant
    df["old_balance_sender"] = old_s
    df["new_balance_sender"] = new_s
    df["old_balance_receiver"] = old_r
    df["new_balance_receiver"] = new_r
    return df


def _defauts_qualite(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Défauts volontaires pour l'exercice de nettoyage."""
    df = df.copy()
    n = len(df)
    df.loc[rng.random(n) < 0.015, "device_id"] = None
    df.loc[rng.random(n) < 0.008, "sender_account_age_days"] = np.nan
    df.loc[rng.random(n) < 0.010, "distance_from_home_km"] = np.nan
    minus = rng.random(n) < 0.003
    df.loc[minus, "sender_country"] = df.loc[minus, "sender_country"].str.lower()
    nul = (rng.random(n) < 0.0004) & (df["is_fraud"] == 0)
    df.loc[nul, "amount_xof"] = 0.0
    doublons = df.sample(frac=0.001, random_state=config.SEED)
    return pd.concat([df, doublons]).sort_values("timestamp").reset_index(drop=True)


def generer(p: Parametres | None = None) -> pd.DataFrame:
    p = p or Parametres()
    rng = np.random.default_rng(p.graine)
    clients = _clients(p, rng)
    legit = _transactions_legitimes(clients, p, rng)
    fraude, nouveaux, sim_swaps = _fraudes(clients, p, rng)
    comptes = pd.concat([clients, nouveaux], ignore_index=True)
    # Un client sur deux qui change de téléphone change aussi de SIM le même jour.
    chg = clients[(clients["date_chgt_tel"] >= 0) & (rng.random(len(clients)) < 0.5)]
    swaps_legit = {c: DEBUT + pd.Timedelta(days=int(j)) - pd.Timedelta(hours=float(h))
                   for c, j, h in zip(chg["client_id"], chg["date_chgt_tel"],
                                      rng.uniform(0, 20, len(chg)))}
    sim_swaps = {**swaps_legit, **sim_swaps}

    df = pd.concat([legit, fraude], ignore_index=True)
    df = df[(df["timestamp"] >= DEBUT) & (df["timestamp"] < DEBUT + pd.Timedelta(days=NB_JOURS))]
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df = _soldes(df, comptes)
    # Une fraude sur un compte déjà vide n'a rien rapporté : elle n'apparaît pas.
    df = df[~((df["fraud_scenario"] != "LEGITIME") & (df["amount_xof"] < 100))].reset_index(drop=True)

    info = comptes.set_index("client_id")
    df["sender_country"] = df["sender_id"].map(info["pays"])
    df["sender_kyc_level"] = df["sender_id"].map(info["kyc"]).astype(int)
    df["sender_issuer_type"] = df["sender_id"].map(info["emetteur"])
    ouverture = DEBUT - pd.to_timedelta(df["sender_id"].map(info["anciennete_j"]), "D")
    df["sender_account_age_days"] = (df["timestamp"] - ouverture).dt.days
    est_client = df["receiver_type"] == "CLIENT"
    df["receiver_country"] = np.where(est_client, df["receiver_id"].map(info["pays"]), df["sender_country"])
    ouverture_r = DEBUT - pd.to_timedelta(df["receiver_id"].map(info["anciennete_j"]), "D")
    df["receiver_account_age_days"] = (df["timestamp"] - ouverture_r).dt.days.where(est_client)
    # On ne peut pas envoyer d'argent à un compte qui n'existe pas encore.
    impossible = est_client & (df["receiver_account_age_days"] < 0) & (df["fraud_scenario"] == "LEGITIME")
    df = df[~impossible].reset_index(drop=True)
    est_client = df["receiver_type"] == "CLIENT"

    # Les virements VIREMENT_INTEROP passent par la plateforme interopérable ;
    # une part est transfrontalière au sein de l'Union.
    df["is_interop"] = (df["tx_type"] == "VIREMENT_INTEROP").astype(int)
    df["is_cross_border"] = (est_client & (df["receiver_country"] != df["sender_country"])).astype(int)

    swap = df["sender_id"].map(sim_swaps)
    jours = (df["timestamp"] - swap).dt.total_seconds() / 86_400
    df["days_since_sim_swap"] = jours.where(jours >= 0).round(2)
    # Changements de SIM légitimes (perte, vol, changement de téléphone).
    rng2 = np.random.default_rng(p.graine + 7)
    legit_swap = rng2.random(len(df)) < 0.006
    cible = legit_swap & df["days_since_sim_swap"].isna()
    df.loc[cible, "days_since_sim_swap"] = np.round(rng2.exponential(10, size=cible.sum()), 2)
    # L'information SIM vient de l'opérateur télécom : elle manque pour une
    # partie des opérations (émetteur bancaire, accord de partage absent).
    df.loc[rng2.random(len(df)) < 0.35, "days_since_sim_swap"] = np.nan

    df["is_fraud"] = (df["fraud_scenario"] != "LEGITIME").astype(int)
    # Moteur de règles existant, comme le champ isFlaggedFraud de PaySim.
    plafond = df["sender_kyc_level"].map(PLAFOND_KYC)
    df["flagged_by_rules"] = ((df["amount_xof"] > 0.95 * plafond)
                              | (df["amount_xof"] > 1_500_000)).astype(int)

    df["transaction_id"] = [f"T{i:08d}" for i in range(len(df))]
    df = _defauts_qualite(df, np.random.default_rng(p.graine + 3))

    colonnes = [
        "transaction_id", "timestamp", "tx_type", "channel", "amount_xof",
        "sender_id", "sender_country", "sender_issuer_type", "sender_kyc_level",
        "sender_account_age_days", "old_balance_sender", "new_balance_sender",
        "receiver_id", "receiver_type", "receiver_country", "receiver_account_age_days",
        "old_balance_receiver", "new_balance_receiver", "is_interop", "is_cross_border",
        "device_id", "days_since_sim_swap", "distance_from_home_km",
        "flagged_by_rules", "is_fraud", "fraud_scenario",
    ]
    return df[colonnes]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-clients", type=int, default=Parametres.n_clients)
    ap.add_argument("--sortie", type=str, default=None, help="chemin CSV ou Parquet")
    ap.add_argument("--csv", action="store_true", help="écrire aussi un CSV complet")
    args = ap.parse_args()

    facteur = args.n_clients / Parametres.n_clients
    p = Parametres(
        n_clients=args.n_clients,
        n_ato=max(5, int(Parametres.n_ato * facteur)),
        n_ingenierie=max(5, int(Parametres.n_ingenierie * facteur)),
        n_structuration=max(3, int(Parametres.n_structuration * facteur)),
    )
    df = generer(p)
    if args.sortie:
        sortie = config.ROOT / args.sortie if not args.sortie.startswith("/") else args.sortie
        (df.to_parquet if str(sortie).endswith(".parquet") else df.to_csv)(sortie, index=False)
    else:
        df.to_parquet(config.RAW_FILE, index=False)
        df.sample(10_000, random_state=config.SEED).sort_values("timestamp").to_csv(
            config.SAMPLE_FILE, index=False)
        if args.csv:
            df.to_csv(config.RAW_CSV, index=False)
    print(f"{len(df):,} opérations, {df['is_fraud'].sum():,} frauduleuses "
          f"({df['is_fraud'].mean():.2%}).")
    print(df["fraud_scenario"].value_counts().to_string())


if __name__ == "__main__":
    main()
