"""Construit les trois notebooks du projet à partir de ce script.

    python tools/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)

ENTETE = """import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", "{:,.4f}".format)
%matplotlib inline
from src import config"""


def md(t):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


def ecrire(nom, cellules):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cellules
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB_DIR / nom)


# ---------------------------------------------------------------- 01
ecrire("01_exploration_et_qualite.ipynb", [
    md("""
# 01. Exploration, qualité des données et tests statistiques

**Question de gestion.** Quelles opérations de paiement mobile et instantané de l'UEMOA sont frauduleuses, et sur quels signaux un établissement peut-il s'appuyer pour les arrêter avant que l'argent ne soit retiré ?

Ce premier notebook ne modélise rien. Il répond à trois questions préalables :

1. Les données sont-elles fiables ? (contrôle qualité, nettoyage)
2. À quoi ressemble la fraude ? (statistique descriptive, visualisation)
3. Les différences observées sont-elles significatives ? (tests d'hypothèses)
"""),
    code(ENTETE),
    md("## 1. Chargement\n\nLe fichier brut est produit par `python -m src.data.generate_dataset`. S'il manque, on le génère."),
    code("""
from src.data.generate_dataset import generer
if not config.RAW_FILE.exists():
    generer().to_parquet(config.RAW_FILE, index=False)
brut = pd.read_parquet(config.RAW_FILE)
print(brut.shape)
brut.head()
"""),
    code("brut.info()"),
    code("brut.describe(include='number').T"),
    md("""
## 2. Contrôle qualité

Avant toute analyse, on recense les défauts. Le simulateur en a introduit volontairement pour reproduire ce que l'on rencontre sur des extractions réelles : doublons, montants nuls, codes pays mal saisis, valeurs manquantes.
"""),
    code("""
from src.data.clean import controler, nettoyer
controler(brut)
"""),
    code("""
# Part des valeurs manquantes par colonne
manquants = brut.isna().mean().sort_values(ascending=False)
manquants[manquants > 0].to_frame("taux_manquant")
"""),
    md("""
Toutes les valeurs manquantes n'ont pas le même sens.

* `receiver_account_age_days` et les soldes du destinataire manquent quand le destinataire n'est pas un client (marchand, agent, facturier). C'est **structurel** : on ne l'impute pas.
* `days_since_sim_swap` manque quand aucun changement de SIM n'est connu ou quand l'opérateur ne partage pas l'information. L'absence est **informative** : on crée une variable indicatrice.
* `device_id`, `sender_account_age_days` et `distance_from_home_km` manquent par **défaut de collecte** : on impute et on garde une trace dans une variable `*_missing`.
"""),
    code("""
df, journal = nettoyer(brut)
journal
"""),
    md("## 3. Le déséquilibre des classes"),
    code("""
t = df["fraud_scenario"].value_counts().to_frame("operations")
t["part"] = t["operations"] / len(df)
t
"""),
    md("""
Moins d'une opération sur cent est frauduleuse. Conséquence directe : un modèle qui déclare tout légitime atteint plus de 99 % d'exactitude. L'exactitude (*accuracy*) est donc inutilisable ici ; on travaillera avec la précision, le rappel et l'aire sous la courbe précision-rappel (PR-AUC).
"""),
    md("## 4. Visualisations"),
    code("""
from src.viz import plots as pl
pl.taux_fraude_par(df, "tx_type");
"""),
    md("La fraude se concentre sur les transferts (P2P et interopérables) et sur les opérations d'espèces. Les paiements marchands, de factures et de crédit téléphonique n'en contiennent pas dans ce jeu : le fraudeur cherche de l'argent retirable."),
    code("pl.distribution_montants(df);"),
    md("Les montants de structuration s'empilent juste sous le plafond KYC 1 (200 000 XOF dans ce simulateur) : c'est la signature du fractionnement. Les autres fraudes ont des montants proches des montants légitimes, ce qui rend inutile une règle fondée sur le seul montant."),
    code("pl.carte_horaire(df);"),
    code("pl.taux_fraude_par(df, 'sender_country');"),
    code("pl.reseau_mules(df[df['timestamp'] <= config.TRAIN_END]);"),
    md("Le graphe des transferts frauduleux montre des comptes collecteurs (en rouge) qui reçoivent de plusieurs victimes. C'est ce qui justifie, plus loin, des variables de réseau (degré entrant, PageRank)."),
    md("""
## 5. Tests d'hypothèses

On teste sur la seule période d'apprentissage pour ne pas tirer de conclusion de données qui serviront ensuite au test.
"""),
    code("""
from src.analysis import stats as st
app = df[df["timestamp"] <= config.TRAIN_END]
st.test_montants(app)
"""),
    md("""
**Lecture.** H0 : les montants frauduleux et légitimes ont la même distribution. Le test de Mann-Whitney rejette H0 (p très faible) et la taille d'effet (corrélation rang-bisériale) est de l'ordre de 0,4 : l'écart est réel et d'ampleur moyenne. Le test de Shapiro-Wilk rejette la normalité même après passage au logarithme, d'où le choix d'un test non paramétrique plutôt qu'un test t de Student.
"""),
    code("pd.DataFrame([st.test_independance(app, c) for c in ['tx_type', 'channel', 'sender_country', 'sender_kyc_level']])"),
    md("""
Le khi-deux rejette l'indépendance pour toutes les variables, mais avec 180 000 observations presque tout devient significatif. Le **V de Cramér** donne l'intensité : le type d'opération est lié à la fraude, le pays très peu. C'est un point classique d'examen : significativité statistique et importance pratique sont deux choses différentes.
"""),
    md("## 6. Visualisation interactive (plotly)\n\nLe fichier `reports/figures/06_fraudes_par_jour.html` s'ouvre dans un navigateur."),
    code("""
import plotly.express as px
j = pl.serie_journaliere_html(df, config.FIGURES_DIR / "06_fraudes_par_jour.html")
j.head()
"""),
    md("""
## À retenir

* Données nettoyées : doublons, montants nuls et codes pays corrigés, valeurs manquantes traitées selon leur nature.
* Classe minoritaire autour de 1 % : métriques adaptées obligatoires.
* Quatre profils de fraude aux signatures différentes : un seul indicateur ne suffira pas.
"""),
])

# ---------------------------------------------------------------- 02
ecrire("02_variables_et_modelisation.ipynb", [
    md("""
# 02. Ingénierie des variables et modélisation

Ce notebook construit les variables explicatives sans fuite d'information, découpe les données dans le temps, compare sept approches et règle le meilleur modèle.
"""),
    code(ENTETE),
    code("""
from src.data.clean import nettoyer
from src.features.build_features import construire, NUMERIQUES, CATEGORIELLES
df, _ = nettoyer(pd.read_parquet(config.RAW_FILE))
df = construire(df, config.TRAIN_END)
print(df.shape, len(NUMERIQUES), "variables numériques,", len(CATEGORIELLES), "catégorielles")
"""),
    md("""
## 1. Les variables et la fuite d'information

Une **fuite** se produit quand une variable contient une information indisponible au moment de la décision. Exemples évités ici :

* `new_balance_sender` : connu seulement après l'opération.
* `fraud_scenario` : étiquette de simulation, équivalente à la cible.
* compteurs par compte calculés sur toute la période : ils intégreraient des opérations futures. On utilise des fenêtres glissantes `closed="left"` qui excluent l'opération courante.
* mesures de graphe calculées sur toutes les données : le graphe est figé à la fin de la période d'apprentissage.
"""),
    code("""
cols = ["device_recent_1d", "sim_swap_lt_2d", "is_new_receiver", "receiver_young_account",
        "cashout_after_credit_1h", "near_kyc_cap", "amount_to_balance", "receiver_in_degree_g"]
df.groupby("fraud_scenario")[cols].mean().round(3)
"""),
    md("Chaque scénario a ses marqueurs : appareil récent et SIM changée pour la prise de contrôle, bénéficiaire jeune et multi-expéditeurs pour l'ingénierie sociale, retrait rapide après crédit pour les mules, montants proches du plafond pour la structuration. Mais aucun marqueur n'est exclusif : des clients honnêtes changent aussi de téléphone ou retirent l'argent d'un transfert familial dans l'heure."),
    code("""
from src.viz import plots as pl
pl.correlations(df.sample(50_000, random_state=0), NUMERIQUES[:30]);
"""),
    md("""
## 2. Découpage temporel

Apprentissage du 1er janvier au 7 février, validation du 8 au 17 février, test du 18 au 28 février. Un découpage aléatoire mélangerait passé et futur et surestimerait la performance.
"""),
    code("""
from src.models import train as tr, evaluate as ev
app, val, test = tr.decouper(df)
X_app, y_app = tr.matrices(app)
X_val, y_val = tr.matrices(val)
X_test, y_test = tr.matrices(test)
pd.DataFrame({n: [len(d), int(d.is_fraud.sum()), d.is_fraud.mean()] for n, d in
              [("apprentissage", app), ("validation", val), ("test", test)]},
             index=["operations", "fraudes", "taux"]).T
"""),
    md("""
## 3. Le modèle économétrique de référence

Avant l'apprentissage automatique, une régression logistique au sens de l'économétrie (statsmodels) donne des **rapports de cotes** interprétables, avec intervalles de confiance. C'est la lecture attendue dans un mémoire de gestion.
"""),
    code("""
from src.analysis import stats as st
variables = ["log_amount", "amount_to_balance", "is_night", "device_recent_1d", "is_new_receiver",
             "receiver_young_account", "sim_swap_lt_2d", "near_kyc_cap", "cashout_after_credit_1h", "is_interop"]
logit = st.logit_econometrique(app, variables)
print("pseudo R2 de McFadden :", round(logit.attrs["pseudo_R2"], 3))
logit.round(3)
"""),
    md("**Lecture.** Un rapport de cotes de 20 pour `device_recent_1d` signifie que, toutes choses égales par ailleurs, les cotes de fraude sont multipliées par 20 quand l'opération part d'un téléphone apparu depuis moins d'un jour sur ce compte."),
    md("## 4. Comparaison des modèles sur la validation"),
    code("""
import time
ratio = float((y_app == 0).sum() / (y_app == 1).sum())
lignes, scores = [], {}
r = val["flagged_by_rules"].astype(float).to_numpy()
scores["Règles actuelles"] = (y_val, r)
lignes.append({"modele": "Règles actuelles", **ev.metriques(y_val, r)})
for nom, m in tr.modeles_candidats(ratio).items():
    t = time.time()
    m.fit(X_app, y_app)
    s = m.predict_proba(X_val)[:, 1]
    scores[nom] = (y_val, s)
    lignes.append({"modele": nom, **ev.metriques(y_val, s),
                   "rappel_a_precision_80": ev.rappel_a_precision(y_val, s),
                   "secondes": round(time.time() - t, 1)})
s_iso = tr.score_isolation_forest(X_app, X_val)
scores["Isolation Forest"] = (y_val, (s_iso - s_iso.min()) / (s_iso.max() - s_iso.min()))
lignes.append({"modele": "Isolation Forest (non supervisé)", **ev.metriques(*scores["Isolation Forest"], 0.9)})
pd.DataFrame(lignes).sort_values("PR-AUC", ascending=False).round(3)
"""),
    code("pl.courbes_pr({k: v for k, v in scores.items() if not k.startswith('Naif')}, base=float(y_val.mean()));"),
    md("""
**Lecture.**

* Les règles actuelles (montant au-dessus du plafond) détectent peu de fraudes et produisent surtout des fausses alertes sur des commerçants honnêtes.
* La ROC-AUC dépasse 0,98 pour presque tous les modèles et ne les départage pas : avec 99 % de négatifs, elle est trop indulgente. La PR-AUC les sépare nettement.
* SMOTE améliore la régression logistique ; les modèles à arbres n'en ont pas besoin, ils gèrent le déséquilibre par la pondération.
* L'Isolation Forest, sans étiquettes, fait mieux que les règles : c'est une option quand on démarre sans historique de fraudes confirmées.
"""),
    md("## 5. Réglage bayésien des hyperparamètres (Optuna)"),
    code("""
reglage = tr.regler_lightgbm(X_app, y_app, X_val, y_val, n_essais=30)
print(reglage["meilleurs_parametres"])
print("PR-AUC validation :", round(reglage["pr_auc_validation"], 4))
reglage["historique"].plot(x="number", y="value", marker="o", legend=False,
                           title="PR-AUC par essai Optuna", xlabel="essai", ylabel="PR-AUC");
"""),
    code("""
import joblib, lightgbm as lgb
modele = lgb.LGBMClassifier(**reglage["meilleurs_parametres"], subsample=0.8, subsample_freq=1,
                            random_state=config.SEED, verbose=-1, n_jobs=-1).fit(X_app, y_app)
joblib.dump(modele, config.MODELS_DIR / "lightgbm_apprentissage.joblib")
"""),
    md("""
## 6. Validation croisée temporelle

Une seule période de validation peut tomber sur des jours atypiques. `TimeSeriesSplit` répète l'exercice sur plusieurs fenêtres successives, toujours en entraînant sur le passé.
"""),
    code("""
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import average_precision_score
X_av = pd.concat([X_app, X_val]); y_av = pd.concat([y_app, y_val])
resultats = []
for i, (a, b) in enumerate(TimeSeriesSplit(n_splits=4).split(X_av)):
    m = lgb.LGBMClassifier(**reglage["meilleurs_parametres"], random_state=config.SEED, verbose=-1)
    m.fit(X_av.iloc[a], y_av.iloc[a])
    resultats.append({"pli": i + 1, "taille_app": len(a),
                      "PR-AUC": average_precision_score(y_av.iloc[b], m.predict_proba(X_av.iloc[b])[:, 1])})
cv = pd.DataFrame(resultats)
print(f"PR-AUC moyenne {cv['PR-AUC'].mean():.3f}, écart-type {cv['PR-AUC'].std():.3f}")
cv
"""),
])

# ---------------------------------------------------------------- 03
ecrire("03_decision_explicabilite_gouvernance.ipynb", [
    md("""
# 03. Décision, explicabilité et gouvernance

Un score n'est pas une décision. Ce notebook fixe le seuil d'alerte selon le coût, mesure la performance sur la période de test jamais vue, explique les alertes et vérifie l'équité et la stabilité du modèle.
"""),
    code(ENTETE),
    code("""
import joblib
from src.data.clean import nettoyer
from src.features.build_features import construire
from src.models import train as tr, evaluate as ev, explain as ex
from src.analysis import stats as st
from src.viz import plots as pl
df, _ = nettoyer(pd.read_parquet(config.RAW_FILE))
df = construire(df, config.TRAIN_END)
app, val, test = tr.decouper(df)
X_val, y_val = tr.matrices(val)
X_test, y_test = tr.matrices(test)
modele = joblib.load(config.MODELS_DIR / "lightgbm_apprentissage.joblib")
"""),
    md("""
## 1. Seuil de décision fondé sur le coût

* Une alerte coûte le temps d'un analyste (2 500 XOF par hypothèse, paramètre `COUT_REVUE_ALERTE_XOF`).
* Une fraude non arrêtée coûte son montant.

Le seuil est choisi sur la **validation**, puis appliqué tel quel au test.
"""),
    code("""
s_val = modele.predict_proba(X_val)[:, 1]
couts = ev.cout_par_seuil(y_val, s_val, val["amount_xof"])
seuil = float(couts.loc[couts["cout_total_xof"].idxmin(), "seuil"])
print("seuil optimal :", seuil)
pl.courbe_cout(couts, seuil);
proches = [(couts["seuil"] - x).abs().idxmin() for x in (seuil, 0.01, 0.1, 0.5)]
couts.loc[proches].set_index("seuil").round(0)
"""),
    md("Le seuil optimal est très inférieur à 0,5 : rater une fraude coûte beaucoup plus cher que vérifier une alerte. Sa valeur absolue importe peu, car le score sert surtout à classer les opérations ; ce qui compte est le volume d'alertes qu'il produit, à rapprocher de la capacité de la cellule fraude. Changer l'hypothèse de coût déplace le seuil : c'est une décision de gestion, pas un paramètre technique."),
    md("## 2. Performance sur la période de test"),
    code("""
s_test = modele.predict_proba(X_test)[:, 1]
pred = (s_test >= seuil).astype(int)
regles = test["flagged_by_rules"].to_numpy()
res = pd.DataFrame({"Modèle": ev.metriques(y_test, s_test, seuil),
                    "Règles": ev.metriques(y_test, regles.astype(float))}).round(4).astype(object)
res.loc["PR-AUC IC95 (bootstrap)", "Modèle"] = str(tuple(round(v, 3) for v in ev.ic_bootstrap(y_test, s_test, n=300)))
res
"""),
    code("pl.matrice_confusion(y_test, pred);"),
    code("""
jours = test["timestamp"].dt.normalize().nunique()
fraude = test.loc[test.is_fraud == 1, "amount_xof"].sum()
pd.Series({
    "alertes par jour (modèle)": pred.sum() / jours,
    "alertes par jour (règles)": regles.sum() / jours,
    "capacité de la cellule fraude": config.CAPACITE_ALERTES_JOUR,
    "montant frauduleux total (XOF)": fraude,
    "part du montant arrêtée par le modèle": test.loc[(pred == 1) & (y_test == 1), "amount_xof"].sum() / fraude,
    "part du montant arrêtée par les règles": test.loc[(regles == 1) & (y_test == 1), "amount_xof"].sum() / fraude,
}).round(3)
"""),
    code("""
mc = ev.test_mcnemar(y_test.to_numpy(), pred, regles)
print(f"McNemar : statistique {mc['statistique']:.1f}, p = {mc['p_valeur']:.2e}")
"""),
    md("Le test de McNemar compare deux classifieurs sur les mêmes observations. H0 : ils se trompent aussi souvent l'un que l'autre. Il est rejeté au seuil de 5 % (p de l'ordre de 0,01), mais l'écart en nombre d'erreurs reste modeste : le modèle remplace des fraudes ratées par des fausses alertes. McNemar compte les erreurs sans les pondérer ; c'est la comparaison des coûts en XOF, plus haut, qui départage vraiment les deux dispositifs. Bon réflexe d'examen : un test statistique répond à la question qu'on lui pose, pas forcément à celle du décideur."),
    code("pl.rappel_par_scenario(test, pred, regles);"),
    md("L'ingénierie sociale reste le scénario le plus difficile : la victime opère elle-même, depuis son téléphone, à une heure normale. Seul le profil du bénéficiaire la trahit. C'est un argument pour mutualiser les informations sur les comptes bénéficiaires entre établissements, ce que permet une infrastructure interopérable."),
    code("pl.calibration(y_test, s_test);"),
    md("## 3. Explicabilité avec SHAP"),
    code("""
X_shap = pd.concat([X_test[y_test == 1], X_test[y_test == 0].sample(2_500, random_state=0)])
explainer, _, sv = ex.valeurs_shap(modele, X_shap, n=len(X_shap))
import shap
shap.plots.beeswarm(sv, max_display=15)
"""),
    code("""
# Pourquoi le modèle a-t-il bloqué cette opération ? Raisons lisibles par un analyste.
cas = test.index[(test["fraud_scenario"] == "INGENIERIE_SOCIALE").to_numpy() & (pred == 1)][0]
print(test.loc[cas, ["transaction_id", "tx_type", "amount_xof", "fraud_scenario"]].to_dict())
ex.raisons_alerte(explainer, X_test.loc[[cas]])
"""),
    code("shap.plots.waterfall(explainer(X_test.loc[[cas]])[0], max_display=10)"),
    md("## 4. Équité entre pays et niveaux KYC"),
    code("ev.performance_par_groupe(test, s_test, seuil, 'sender_country').round(3)"),
    code("ev.performance_par_groupe(test, s_test, seuil, 'sender_kyc_level').round(3)"),
    md("""
Le rappel est homogène entre pays. En revanche, les clients de niveau KYC 1 reçoivent beaucoup plus d'alertes, avec une précision plus faible : ils supportent davantage de blocages injustifiés. Pour une politique d'inclusion financière, c'est un coût à mesurer et à corriger (seuil différencié, revue prioritaire, parcours de déblocage rapide).
"""),
    md("## 5. Stabilité : indice de stabilité de population (PSI)"),
    code("""
pd.Series({c: st.psi(app[c], test[c]) for c in
           ["log_amount", "amount_to_balance", "sender_n_24h", "receiver_in_degree_g",
            "minutes_since_last_credit", "hour"]}).round(4).to_frame("PSI")
"""),
    md("""
Une variable dérive : `minutes_since_last_credit`. Ce n'est pas un changement de comportement des clients mais un **effet de démarrage** : en début de période, l'historique des crédits est vide. Ce type de dérive artificielle est fréquent dans les variables cumulatives et doit être documenté avant la mise en production.

## Conclusion

* Le modèle arrête l'essentiel du montant frauduleux pour un volume d'alertes compatible avec la capacité d'une cellule fraude.
* Chaque alerte est motivée par ses cinq principaux facteurs, ce qui répond aux exigences d'explicabilité et d'audit.
* Les limites sont connues : données simulées, étiquettes supposées complètes, coûts hypothétiques, pénalité plus forte pour les petits comptes.
"""),
])
print("notebooks écrits dans", NB_DIR)
