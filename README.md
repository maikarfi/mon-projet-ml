# Détection de la fraude dans les paiements mobiles et instantanés de l'UEMOA

Projet complet de machine learning en Python, de la donnée brute à la décision : simulation d'un jeu de données réaliste, contrôle qualité, exploration, tests statistiques, ingénierie de variables sans fuite, comparaison de huit approches, réglage bayésien, seuil fixé par le coût, explicabilité, équité et stabilité.

Le sujet sert de terrain empirique à une thèse de DBA sur la gouvernance des risques cyber et la résilience opérationnelle de l'écosystème des paiements interopérables de l'UEMOA. Le dépôt contient aussi un guide pas à pas et un sujet d'examen de niveau master.

## Résultats

Période de test du 18 au 28 février 2026, jamais utilisée pendant la mise au point (59 513 opérations, 523 fraudes) :

| Indicateur | Règles actuelles | Modèle LightGBM |
|---|---|---|
| PR-AUC | 0,012 | **0,893** (IC 95 % : 0,871 à 0,912) |
| Rappel (fraudes détectées) | 6,3 % | **97,3 %** |
| Précision (alertes justifiées) | 6,4 % | 37,3 % |
| Alertes par jour | 47 | 124 (capacité supposée : 150) |
| Montant frauduleux arrêté | 25,3 % | **98,9 %** (31,1 M sur 31,4 M XOF) |

Comparaison des modèles sur la période de validation :

| Modèle | PR-AUC | ROC-AUC | Rappel à 80 % de précision |
|---|---|---|---|
| LightGBM | 0,914 | 0,998 | 0,867 |
| XGBoost | 0,912 | 0,998 | 0,846 |
| Forêt aléatoire | 0,882 | 0,997 | 0,795 |
| Régression logistique + SMOTE | 0,739 | 0,987 | 0,552 |
| Régression logistique | 0,705 | 0,989 | 0,524 |
| Isolation Forest (sans étiquettes) | 0,355 | 0,862 | 0,152 |
| Règles actuelles | 0,027 | 0,561 | 0 |
| Modèle naïf | 0,010 | 0,500 | 0 |

La ROC-AUC dépasse 0,98 pour tous les modèles supervisés et ne les départage pas ; la PR-AUC, adaptée aux classes rares, les sépare nettement.

Part des fraudes détectées par scénario (test) : prise de contrôle après changement de SIM 98,8 %, retraits de mules 99,0 %, structuration 100 %, ingénierie sociale 85,5 %. L'ingénierie sociale résiste le mieux, car la victime opère elle-même depuis son téléphone habituel.

Point de vigilance : les clients de niveau KYC 1 reçoivent 3,4 % d'alertes avec une précision de 29 %, contre 1 % et 70 % pour le niveau 2. Ils supportent davantage de blocages injustifiés, ce qui pèse sur l'inclusion financière.

Ces chiffres portent sur des **données simulées**. Sur données réelles, avec des étiquettes incomplètes et des fraudeurs qui s'adaptent, les performances seront plus faibles.

![Courbes précision-rappel](reports/figures/08_courbes_pr_validation.png)
![Rappel par scénario](reports/figures/12_rappel_par_scenario.png)
![SHAP](reports/figures/13_shap_resume.png)

## Démarrage rapide

```bash
git clone https://github.com/maikarfi/mon-projet-ml.git
cd mon-projet-ml
conda env create -f environment.yml && conda activate fraude-uemoa   # ou : pip install -r requirements.txt

python -m src.data.generate_dataset   # génère les 308 000 opérations (quelques secondes)
pytest                                # 8 tests, dont un test anti-fuite
python -m src.pipeline                # tout le projet, environ 10 minutes
jupyter lab notebooks/                # les trois notebooks commentés
```

Avec `make` : `make tout`.

## Contenu

| Dossier ou fichier | Contenu |
|---|---|
| `docs/GUIDE_PAS_A_PAS.md` | le projet expliqué étape par étape, de la question de gestion à Git |
| `docs/SUJET_EXAMEN.md` | sujet d'examen type sur 100 points, extension doctorale et éléments de corrigé |
| `docs/DICTIONNAIRE_DONNEES.md` | colonnes, scénarios de fraude, défauts de qualité, jeux réels pour aller plus loin |
| `notebooks/01_exploration_et_qualite.ipynb` | qualité, nettoyage, visualisations, tests d'hypothèses |
| `notebooks/02_variables_et_modelisation.ipynb` | variables, découpage temporel, logit économétrique, comparaison, Optuna, validation croisée |
| `notebooks/03_decision_explicabilite_gouvernance.ipynb` | seuil par le coût, test final, McNemar, SHAP, équité, PSI |
| `src/` | code réutilisable : simulation, nettoyage, variables, modèles, évaluation, graphiques |
| `tests/` | tests automatiques (pytest) |
| `reports/` | figures et `metrics.json` (tous les résultats chiffrés) |
| `data/sample/` | échantillon de 10 000 opérations au format CSV |

## Le jeu de données

Simulation inspirée de PaySim (Lopez-Rojas, Elmir et Axelsson, 2016), adaptée à l'UEMOA : 20 000 clients dans huit pays, deux mois d'opérations en XOF, émetteurs de monnaie électronique, banques et IMF, virements interopérables, plafonds par niveau KYC. Quatre scénarios de fraude (prise de contrôle après changement de SIM, ingénierie sociale, structuration sous le plafond, retraits de mules) et des comportements légitimes qui leur ressemblent. Des défauts de qualité sont introduits volontairement pour l'exercice de nettoyage. Détails dans `docs/DICTIONNAIRE_DONNEES.md`.

## Bibliothèques

numpy, pandas, pyarrow, scipy, statsmodels, matplotlib, seaborn, plotly, networkx, scikit-learn, imbalanced-learn, xgboost, lightgbm, optuna, shap, joblib, pytest, nbformat, nbconvert. Le rôle de chacune est décrit en annexe du guide.

## Limites

* Données simulées : les distributions et les plafonds KYC sont illustratifs et ne reproduisent ni un texte réglementaire ni les données d'un établissement.
* Étiquettes supposées complètes, alors qu'une partie des fraudes réelles n'est jamais déclarée.
* Coûts d'alerte et de fraude hypothétiques, paramétrables dans `src/config.py`.
* Les mesures de réseau sont figées à la fin de la période d'apprentissage ; en production, il faudrait les recalculer régulièrement.
