"""Contrôle qualité et nettoyage des données brutes."""
from __future__ import annotations

import numpy as np
import pandas as pd

COLONNES_ATTENDUES = {
    "transaction_id": "object", "timestamp": "datetime64[ns]", "tx_type": "object",
    "channel": "object", "amount_xof": "float64", "sender_id": "object",
    "sender_country": "object", "sender_kyc_level": "int64", "is_fraud": "int64",
}
PAYS_UEMOA = {"SN", "CI", "ML", "BF", "NE", "BJ", "TG", "GW"}


def controler(df: pd.DataFrame) -> pd.DataFrame:
    """Dresse l'état des lieux qualité : une ligne par contrôle."""
    controles = [
        ("Lignes", len(df), ""),
        ("Doublons exacts", int(df.duplicated().sum()), "à supprimer"),
        ("Identifiants de transaction en double", int(df["transaction_id"].duplicated().sum()), "copies de lignes"),
        ("Montants nuls ou négatifs", int((df["amount_xof"] <= 0).sum()), "erreurs techniques"),
        ("Codes pays hors norme", int((~df["sender_country"].isin(PAYS_UEMOA)).sum()), "casse à corriger"),
        ("Appareil manquant", int(df["device_id"].isna().sum()), "imputer et signaler"),
        ("Ancienneté du compte manquante", int(df["sender_account_age_days"].isna().sum()), "imputer par la médiane KYC"),
        ("Distance manquante", int(df["distance_from_home_km"].isna().sum()), "imputer par la médiane"),
        ("Information SIM absente", int(df["days_since_sim_swap"].isna().sum()), "absence normale : variable indicatrice"),
    ]
    manquantes = [c for c in COLONNES_ATTENDUES if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {manquantes}")
    return pd.DataFrame(controles, columns=["controle", "valeur", "traitement"])


def nettoyer(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Applique les corrections et renvoie un journal des opérations."""
    journal: dict[str, int] = {"lignes_initiales": len(df)}
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    avant = len(df)
    df = df.drop_duplicates()
    journal["doublons_supprimes"] = avant - len(df)

    avant = len(df)
    df = df[df["amount_xof"] > 0]
    journal["montants_nuls_supprimes"] = avant - len(df)

    df["sender_country"] = df["sender_country"].str.upper()
    df["receiver_country"] = df["receiver_country"].str.upper()

    df["device_missing"] = df["device_id"].isna().astype(int)
    df["device_id"] = df["device_id"].fillna("INCONNU")

    df["account_age_missing"] = df["sender_account_age_days"].isna().astype(int)
    mediane = df.groupby("sender_kyc_level")["sender_account_age_days"].transform("median")
    df["sender_account_age_days"] = df["sender_account_age_days"].fillna(mediane)

    df["distance_missing"] = df["distance_from_home_km"].isna().astype(int)
    df["distance_from_home_km"] = df["distance_from_home_km"].fillna(
        df["distance_from_home_km"].median())

    df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    journal["lignes_finales"] = len(df)
    assert df["transaction_id"].is_unique, "identifiants de transaction non uniques"
    assert np.isfinite(df["amount_xof"]).all()
    return df, journal
