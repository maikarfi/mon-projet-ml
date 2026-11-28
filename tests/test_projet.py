"""Tests automatiques. Lancer : pytest -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.clean import nettoyer
from src.data.generate_dataset import Parametres, generer
from src.features.build_features import CATEGORIELLES, NUMERIQUES, construire
from src.models import evaluate as ev
from src.models import train as tr


@pytest.fixture(scope="module")
def petit_jeu() -> pd.DataFrame:
    p = Parametres(n_clients=1_500, n_marchands=150, n_agents=60, n_ato=20,
                   n_ingenierie=25, n_structuration=6, n_escrocs=9)
    return generer(p)


@pytest.fixture(scope="module")
def propre(petit_jeu):
    df, _ = nettoyer(petit_jeu)
    return df


def test_generation_reproductible():
    p = Parametres(n_clients=600, n_ato=5, n_ingenierie=5, n_structuration=3, n_escrocs=6)
    a, b = generer(p), generer(p)
    pd.testing.assert_frame_equal(a, b)


def test_schema_et_taux_de_fraude(petit_jeu):
    assert {"transaction_id", "timestamp", "amount_xof", "is_fraud"} <= set(petit_jeu.columns)
    assert 0.002 < petit_jeu["is_fraud"].mean() < 0.05
    assert set(petit_jeu["fraud_scenario"].unique()) >= {"LEGITIME", "ATO_SIM_SWAP"}


def test_soldes_coherents(petit_jeu):
    debits = petit_jeu[petit_jeu["tx_type"] != "CASH_IN"]
    ecart = (debits["old_balance_sender"] - debits["amount_xof"] - debits["new_balance_sender"]).abs()
    assert (ecart < 1).mean() > 0.99


def test_nettoyage(petit_jeu, propre):
    assert propre["transaction_id"].is_unique
    assert (propre["amount_xof"] > 0).all()
    assert propre["sender_country"].str.isupper().all()
    assert propre["device_id"].notna().all()
    assert len(propre) < len(petit_jeu)


def test_pas_de_fuite_temporelle(propre):
    """Les variables d'une opération ne doivent pas changer si l'on supprime
    les opérations postérieures : sinon le modèle regarde l'avenir."""
    coupure = propre["timestamp"].quantile(0.6)
    complet = construire(propre, config.TRAIN_END)
    passe = construire(propre[propre["timestamp"] <= coupure], config.TRAIN_END)
    cles = [c for c in NUMERIQUES if not c.endswith("_g")]  # le graphe est figé à part
    a = complet.set_index("transaction_id").loc[passe["transaction_id"], cles]
    b = passe.set_index("transaction_id")[cles]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index(), check_dtype=False, atol=1e-6)


def test_aucune_colonne_interdite(propre):
    feats = construire(propre, config.TRAIN_END)
    X, _ = tr.matrices(feats)
    assert not set(config.COLONNES_INTERDITES) & set(X.columns)
    assert list(X.columns) == NUMERIQUES + CATEGORIELLES
    assert not X[NUMERIQUES].isna().any().any()


def test_metriques_cas_limites():
    y = np.array([0, 0, 0, 1, 1])
    parfait = ev.metriques(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]))
    assert parfait["PR-AUC"] == pytest.approx(1.0)
    assert parfait["Rappel"] == 1.0


def test_cout_par_seuil():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.6, 0.4, 0.9])
    montants = np.array([1_000, 1_000, 50_000, 80_000])
    t = ev.cout_par_seuil(y, score, montants, cout_alerte=100, seuils=np.array([0.05, 0.5, 0.95]))
    # Seuil très bas : tout est alerté, aucune perte ; seuil très haut : tout est perdu.
    assert t.iloc[0]["perte_fraude_xof"] == 0
    assert t.iloc[-1]["perte_fraude_xof"] == 130_000
    assert t.iloc[-1]["alertes"] == 0
