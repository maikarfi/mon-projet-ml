"""Pipeline complet, de la donnée brute au rapport de résultats.

    python -m src.pipeline              # exécution complète (environ 5 minutes)
    python -m src.pipeline --rapide     # moins d'essais Optuna, pour tester
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")  # pas d'affichage à l'écran en mode script

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.analysis import stats as st
from src.data.clean import controler, nettoyer
from src.data.generate_dataset import generer
from src.features.build_features import NUMERIQUES, construire
from src.models import evaluate as ev
from src.models import explain as ex
from src.models import train as tr
from src.viz import plots as pl

F = config.FIGURES_DIR


def etape(msg: str) -> None:
    print(f"\n=== {msg}")


def main(rapide: bool = False) -> dict:
    res: dict = {}
    t0 = time.time()

    etape("1. Données brutes")
    if not config.RAW_FILE.exists():
        generer().to_parquet(config.RAW_FILE, index=False)
    brut = pd.read_parquet(config.RAW_FILE)
    qualite = controler(brut)
    print(qualite.to_string(index=False))
    res["qualite"] = qualite.to_dict("records")

    etape("2. Nettoyage")
    df, journal = nettoyer(brut)
    res["nettoyage"] = journal
    print(journal)

    etape("3. Statistique descriptive et tests")
    app_brut = df[df["timestamp"] <= config.TRAIN_END]
    res["test_montants"] = st.test_montants(app_brut)
    res["tests_independance"] = [st.test_independance(app_brut, c)
                                 for c in ["tx_type", "channel", "sender_country", "sender_kyc_level"]]
    print(res["test_montants"])
    pl.taux_fraude_par(df, "tx_type", F / "01_taux_fraude_type.png")
    pl.taux_fraude_par(df, "sender_country", F / "02_taux_fraude_pays.png")
    pl.distribution_montants(df, F / "03_distribution_montants.png")
    pl.carte_horaire(df, F / "04_carte_horaire.png")
    pl.reseau_mules(df[df["timestamp"] <= config.TRAIN_END], F / "05_reseau_mules.png")
    pl.serie_journaliere_html(df, F / "06_fraudes_par_jour.html")

    etape("4. Ingénierie des variables")
    df = construire(df, config.TRAIN_END)
    df.to_parquet(config.FEATURES_FILE, index=False)
    pl.correlations(df.sample(50_000, random_state=0), NUMERIQUES[:30], F / "07_correlations.png")

    etape("5. Découpage temporel")
    app, val, test = tr.decouper(df)
    X_app, y_app = tr.matrices(app)
    X_val, y_val = tr.matrices(val)
    X_test, y_test = tr.matrices(test)
    res["decoupage"] = {n: {"operations": len(d), "fraudes": int(d["is_fraud"].sum()),
                            "taux": float(d["is_fraud"].mean()),
                            "debut": str(d["timestamp"].min()), "fin": str(d["timestamp"].max())}
                        for n, d in [("apprentissage", app), ("validation", val), ("test", test)]}
    print(pd.DataFrame(res["decoupage"]).T)

    etape("6. Modèle économétrique de référence (logit)")
    variables_logit = ["log_amount", "amount_to_balance", "is_night", "device_recent_1d",
                       "is_new_receiver", "receiver_young_account", "sim_swap_lt_2d",
                       "near_kyc_cap", "cashout_after_credit_1h", "is_interop"]
    logit = st.logit_econometrique(app, variables_logit)
    print(logit.round(3).to_string())
    res["logit"] = {"pseudo_R2": logit.attrs["pseudo_R2"], "AIC": logit.attrs["AIC"],
                    "coefficients": logit.round(4).reset_index(names="variable").to_dict("records")}

    etape("7. Comparaison des modèles (validation)")
    ratio = float((y_app == 0).sum() / (y_app == 1).sum())
    candidats = tr.modeles_candidats(ratio)
    comparaison, scores_val = [], {}
    regles_val = val["flagged_by_rules"].to_numpy().astype(float)
    scores_val["Règles actuelles"] = (y_val, regles_val)
    comparaison.append({"modele": "Règles actuelles", **ev.metriques(y_val, regles_val),
                        "rappel_a_precision_80": ev.rappel_a_precision(y_val, regles_val), "secondes": 0})
    for nom, m in candidats.items():
        t = time.time()
        m.fit(X_app, y_app)
        s = m.predict_proba(X_val)[:, 1]
        scores_val[nom] = (y_val, s)
        comparaison.append({"modele": nom, **ev.metriques(y_val, s),
                            "rappel_a_precision_80": ev.rappel_a_precision(y_val, s),
                            "secondes": round(time.time() - t, 1)})
        print(f"{nom:32s} PR-AUC={comparaison[-1]['PR-AUC']:.3f}")
    s_iso = tr.score_isolation_forest(X_app, X_val)
    s_iso = (s_iso - s_iso.min()) / (s_iso.max() - s_iso.min())
    scores_val["Isolation Forest (non supervisé)"] = (y_val, s_iso)
    comparaison.append({"modele": "Isolation Forest (non supervisé)", **ev.metriques(y_val, s_iso, 0.9),
                        "rappel_a_precision_80": ev.rappel_a_precision(y_val, s_iso), "secondes": None})
    comparaison = pd.DataFrame(comparaison).sort_values("PR-AUC", ascending=False)
    print(comparaison.round(3).to_string(index=False))
    res["comparaison_validation"] = comparaison.round(4).to_dict("records")
    pl.courbes_pr({k: v for k, v in scores_val.items() if not k.startswith("Naif")},
                  F / "08_courbes_pr_validation.png", base=float(y_val.mean()))

    etape("8. Réglage bayésien de LightGBM (Optuna)")
    reglage = tr.regler_lightgbm(X_app, y_app, X_val, y_val, n_essais=8 if rapide else 30)
    res["optuna"] = {"meilleurs_parametres": reglage["meilleurs_parametres"],
                     "pr_auc_validation": reglage["pr_auc_validation"]}
    print(res["optuna"])
    modele = lgb.LGBMClassifier(**reglage["meilleurs_parametres"], subsample=0.8, subsample_freq=1,
                                random_state=config.SEED, verbose=-1, n_jobs=-1)
    modele.fit(X_app, y_app)

    joblib.dump(modele, config.MODELS_DIR / "lightgbm_apprentissage.joblib")

    etape("9. Seuil de décision par le coût (validation)")
    s_val = modele.predict_proba(X_val)[:, 1]
    couts = ev.cout_par_seuil(y_val, s_val, val["amount_xof"])
    seuil = float(couts.loc[couts["cout_total_xof"].idxmin(), "seuil"])
    res["seuil_optimal"] = seuil
    pl.courbe_cout(couts, seuil, F / "09_cout_seuil.png")
    print(f"seuil retenu : {seuil:.4f}")

    etape("10. Évaluation finale sur la période de test (jamais vue)")
    s_test = modele.predict_proba(X_test)[:, 1]
    pred = (s_test >= seuil).astype(int)
    regles_test = test["flagged_by_rules"].to_numpy()
    m_test = ev.metriques(y_test, s_test, seuil)
    m_test["PR-AUC_IC95"] = ev.ic_bootstrap(y_test, s_test, n=200 if rapide else 500)
    m_test["rappel_a_precision_80"] = ev.rappel_a_precision(y_test, s_test)
    m_regles = ev.metriques(y_test, regles_test.astype(float), 0.5)
    jours_test = test["timestamp"].dt.normalize().nunique()
    montant_fraude = test.loc[test["is_fraud"] == 1, "amount_xof"].sum()
    economie = {
        "jours": int(jours_test),
        "alertes_par_jour_modele": float(pred.sum() / jours_test),
        "alertes_par_jour_regles": float(regles_test.sum() / jours_test),
        "montant_fraude_total_xof": float(montant_fraude),
        "montant_arrete_modele_xof": float(test.loc[(pred == 1) & (y_test == 1), "amount_xof"].sum()),
        "montant_arrete_regles_xof": float(test.loc[(regles_test == 1) & (y_test == 1), "amount_xof"].sum()),
    }
    res["test"] = {"modele": m_test, "regles": m_regles, "economie": economie,
                   "mcnemar_modele_vs_regles": ev.test_mcnemar(y_test.to_numpy(), pred, regles_test)}
    print(json.dumps(res["test"], indent=1, default=str))
    pl.matrice_confusion(y_test, pred, F / "10_matrice_confusion.png")
    pl.calibration(y_test, s_test, F / "11_calibration.png")
    pl.rappel_par_scenario(test, pred, regles_test, F / "12_rappel_par_scenario.png")
    par_scen = (test.assign(alerte=pred, regle=regles_test)[test["is_fraud"] == 1]
                .groupby("fraud_scenario")[["alerte", "regle"]].mean())
    res["rappel_par_scenario"] = par_scen.round(3).reset_index().to_dict("records")

    etape("11. Équité et stabilité")
    res["equite_pays"] = ev.performance_par_groupe(test, s_test, seuil, "sender_country").round(3).to_dict("records")
    res["equite_kyc"] = ev.performance_par_groupe(test, s_test, seuil, "sender_kyc_level").round(3).to_dict("records")
    res["psi"] = {c: round(st.psi(app[c], test[c]), 4)
                  for c in ["log_amount", "amount_to_balance", "sender_n_24h", "receiver_in_degree_g",
                            "minutes_since_last_credit", "hour"]}
    print(res["psi"])

    etape("12. Explicabilité (SHAP)")
    X_shap = pd.concat([X_test[y_test == 1], X_test[y_test == 0].sample(2_500, random_state=0)])
    explainer, _, sv = ex.valeurs_shap(modele, X_shap, n=len(X_shap))
    ex.figure_resume(sv, F / "13_shap_resume.png")
    res["shap_top"] = ex.importance_globale(sv).round(4).to_dict("records")
    idx_ato = test.index[(test["fraud_scenario"] == "ATO_SIM_SWAP").to_numpy() & (pred == 1)]
    if len(idx_ato):
        exemple = X_test.loc[[idx_ato[0]]]
        res["exemple_alerte"] = {
            "transaction_id": test.loc[idx_ato[0], "transaction_id"],
            "score": float(modele.predict_proba(exemple)[:, 1][0]),
            "raisons": ex.raisons_alerte(explainer, exemple).astype(str).to_dict("records"),
        }

    etape("13. Modèle de production (réentraîné sur apprentissage + validation)")
    X_av = pd.concat([X_app, X_val])
    y_av = pd.concat([y_app, y_val])
    prod = lgb.LGBMClassifier(**reglage["meilleurs_parametres"], subsample=0.8, subsample_freq=1,
                              random_state=config.SEED, verbose=-1, n_jobs=-1).fit(X_av, y_av)
    joblib.dump({"modele": prod, "seuil": seuil, "variables": list(X_av.columns)},
                config.MODELS_DIR / "lightgbm_fraude.joblib")

    res["duree_secondes"] = round(time.time() - t0, 1)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(res, indent=2, default=str, ensure_ascii=False))
    print(f"\nTerminé en {res['duree_secondes']} s. Résultats : reports/metrics.json")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapide", action="store_true")
    main(ap.parse_args().rapide)
