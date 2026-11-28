"""Paramètres centraux du projet.

Tous les chemins sont construits avec pathlib à partir de la racine du dépôt,
pour que le projet tourne à l'identique sous Windows, macOS, Linux ou Colab.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

RAW_FILE = RAW_DIR / "transactions_uemoa.parquet"
RAW_CSV = RAW_DIR / "transactions_uemoa.csv"
SAMPLE_FILE = SAMPLE_DIR / "transactions_uemoa_echantillon.csv"
FEATURES_FILE = PROCESSED_DIR / "features.parquet"

SEED = 42
TARGET = "is_fraud"

# Découpage temporel : on entraîne sur le passé, on teste sur le futur.
TRAIN_END = "2026-02-07 23:59:59"
VALID_END = "2026-02-17 23:59:59"

# Hypothèses économiques pour le seuil de décision (en francs CFA).
COUT_REVUE_ALERTE_XOF = 2_500       # coût d'un analyste pour traiter une alerte
TAUX_RECUPERATION_FRAUDE = 0.0      # part d'une fraude ratée récupérée après coup
CAPACITE_ALERTES_JOUR = 150         # alertes qu'une cellule fraude traite par jour

# Colonnes qui ne doivent jamais entrer dans le modèle.
COLONNES_INTERDITES = [
    "is_fraud",
    "fraud_scenario",      # étiquette de simulation : fuite de cible
    "transaction_id",
    "sender_id",
    "receiver_id",
    "device_id",
    "timestamp",
    "new_balance_sender",  # connue après l'opération : fuite temporelle
    "new_balance_receiver",
]

for _d in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, FIGURES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
