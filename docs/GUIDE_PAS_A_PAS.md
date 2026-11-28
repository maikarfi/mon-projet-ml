# Guide pas à pas : un projet complet de machine learning en Python

Ce guide suit le projet de bout en bout, dans l'ordre où on le mène réellement. Chaque étape indique ce qu'on fait, pourquoi, avec quelle bibliothèque, et où se trouve le code. Le sujet, la détection de la fraude dans les paiements mobiles et instantanés de l'UEMOA, a été choisi pour servir de terrain empirique à une thèse sur la gouvernance des risques cyber de l'écosystème des paiements interopérables.

## Sommaire

0. Cadrer le problème
1. Installer l'environnement
2. Organiser le dépôt
3. Obtenir les données
4. Contrôler et nettoyer
5. Explorer et tester
6. Construire les variables sans fuite
7. Découper dans le temps
8. Poser un modèle de référence économétrique
9. Comparer les modèles d'apprentissage
10. Traiter le déséquilibre des classes
11. Régler les hyperparamètres
12. Choisir le seuil par le coût
13. Évaluer sur le test
14. Expliquer les décisions
15. Vérifier l'équité et la stabilité
16. Industrialiser : tests, pipeline, sauvegarde
17. Versionner avec Git et GitHub
18. Réutiliser le projet dans la thèse

Les bibliothèques et leur rôle sont résumés en annexe.

---

## 0. Cadrer le problème

Un projet de machine learning commence par une question de gestion, pas par un algorithme.

* **Question** : parmi les opérations de paiement mobile et instantané, lesquelles sont frauduleuses, et comment les arrêter avant que l'argent ne soit retiré ?
* **Type de problème** : classification binaire supervisée (fraude ou non), avec une classe positive rare (environ 1 %).
* **Décision visée** : bloquer ou mettre en attente une opération et l'envoyer à un analyste.
* **Critère de succès** : réduire le montant perdu sans dépasser la capacité de la cellule fraude (150 alertes par jour dans nos hypothèses) et sans pénaliser injustement une catégorie de clients.
* **Contraintes** : explicabilité des alertes (audit, superviseur, réclamation client), données personnelles, temps réel.

Écrire ce cadrage avant de coder évite le travers le plus courant : optimiser une métrique qui ne sert pas la décision.

## 1. Installer l'environnement

Avec Anaconda ou Miniconda (recommandé sous Windows) :

```bash
conda env create -f environment.yml
conda activate fraude-uemoa
```

Ou avec pip dans un environnement virtuel :

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Vérification : `python -c "import pandas, sklearn, lightgbm, shap; print('ok')"`.

Pour travailler : JupyterLab (`jupyter lab`) pour les notebooks, VS Code pour les modules Python.

## 2. Organiser le dépôt

```
mon-projet-ml/
├── data/
│   ├── raw/            données brutes (non versionnées, régénérées)
│   ├── processed/      variables calculées
│   └── sample/         échantillon de 10 000 lignes, versionné
├── docs/               guide, sujet d'examen, dictionnaire
├── models/             modèles sauvegardés (non versionnés)
├── notebooks/          analyse commentée, exécutée
├── reports/
│   ├── figures/        graphiques produits
│   └── metrics.json    tous les résultats chiffrés
├── src/                code réutilisable
│   ├── config.py       chemins et paramètres
│   ├── data/           simulation et nettoyage
│   ├── features/       ingénierie des variables
│   ├── models/         entraînement, évaluation, explicabilité
│   ├── analysis/       statistique inférentielle
│   ├── viz/            graphiques
│   └── pipeline.py     enchaînement complet
├── tests/              tests automatiques (pytest)
└── tools/              génération des notebooks
```

Le principe : les notebooks racontent et montrent, les modules `src/` font le travail. Une fonction écrite une fois dans `src/` sert au notebook, au pipeline et aux tests. Tous les chemins passent par `src/config.py` et `pathlib`, ce qui rend le projet portable entre Windows, macOS, Linux et Colab.

## 3. Obtenir les données

Les données de transactions réelles sont confidentielles. Trois options existent :

1. Données internes d'un établissement, anonymisées, sous convention de recherche.
2. Jeux publics : PaySim (mobile money, Kaggle), Credit Card Fraud (ULB), IEEE-CIS.
3. Simulation calibrée sur le contexte étudié.

Ce projet retient la troisième, sur le modèle de PaySim, pour coller au contexte UEMOA : huit pays, franc CFA, émetteurs de monnaie électronique, banques et IMF, virements interopérables, niveaux KYC. Le simulateur (`src/data/generate_dataset.py`) génère 20 000 clients, leurs opérations légitimes sur deux mois, quatre scénarios de fraude et des défauts de qualité volontaires.

```bash
python -m src.data.generate_dataset
```

Deux choix méritent d'être expliqués dans un mémoire.

* La graine aléatoire est fixée (`SEED = 42`) : tout le monde obtient exactement les mêmes données, ce qui rend les résultats reproductibles.
* Une première version du simulateur rendait la fraude trop facile à séparer (PR-AUC de 1,00). Des comportements légitimes ressemblant à la fraude ont été ajoutés : changements de téléphone et de SIM, comptes récents, retraits rapides après un transfert familial, commerçants proches du plafond. Un résultat parfait sur des données simulées doit toujours faire soupçonner la simulation, pas célébrer le modèle.

Le dictionnaire complet est dans `docs/DICTIONNAIRE_DONNEES.md`.

## 4. Contrôler et nettoyer

Bibliothèque : **pandas**. Code : `src/data/clean.py`.

La fonction `controler()` dresse l'état des lieux : doublons, montants nuls, codes pays hors norme, valeurs manquantes par colonne. La fonction `nettoyer()` applique les corrections et tient un journal.

Le point important est de **qualifier** chaque valeur manquante avant de la traiter.

| Nature de l'absence | Exemple | Traitement |
|---|---|---|
| Structurelle | ancienneté du bénéficiaire quand c'est un marchand | ne pas imputer |
| Informative | pas d'information de changement de SIM | variable indicatrice, valeur par défaut |
| Défaut de collecte | identifiant d'appareil manquant | imputation et indicatrice `*_missing` |

Remplacer mécaniquement toutes les valeurs manquantes par la moyenne détruit de l'information et peut créer des biais.

## 5. Explorer et tester

Bibliothèques : **matplotlib**, **seaborn**, **plotly**, **networkx**, **scipy**. Notebook : `01_exploration_et_qualite.ipynb`.

L'exploration répond à trois questions : quelle est la forme des données, où se trouve la fraude, et les écarts observés sont-ils significatifs.

* Taux de fraude par type d'opération et par pays (diagrammes en barres).
* Distribution des montants par scénario sur échelle logarithmique (violons) : la structuration s'empile juste sous le plafond KYC.
* Carte de chaleur jour × heure (seaborn `heatmap`).
* Graphe des transferts frauduleux (networkx) : les comptes collecteurs apparaissent.
* Série journalière interactive (plotly), exportée en HTML.

Puis les tests, sur la seule période d'apprentissage :

* **Mann-Whitney** pour comparer les montants : les montants ne sont pas normaux (Shapiro-Wilk), donc pas de test t. Taille d'effet : corrélation rang-bisériale.
* **Khi-deux** et **V de Cramér** pour les variables catégorielles. Avec 190 000 observations tout est significatif ; le V de Cramér dit si l'association compte en pratique.

## 6. Construire les variables sans fuite

Bibliothèques : **pandas**, **numpy**, **networkx**. Code : `src/features/build_features.py`.

C'est l'étape qui fait la qualité d'un modèle de fraude. 43 variables numériques et 5 catégorielles sont construites en six familles.

| Famille | Exemples | Ce qu'elle capte |
|---|---|---|
| Temps | heure, nuit, week-end | opérations à des heures inhabituelles |
| Montant | log du montant, part du solde, proximité du plafond KYC | vidage de compte, structuration |
| Historique de l'émetteur | nombre d'opérations sur 1 h et 24 h, écart au montant habituel, délai depuis la dernière opération | rafales, rupture de comportement |
| Appareil et SIM | nouvel appareil, appareil apparu depuis moins d'un jour, SIM changée depuis moins de deux jours | prise de contrôle du compte |
| Bénéficiaire | nombre d'expéditeurs distincts, compte jeune, nouveau bénéficiaire | comptes mules et escrocs |
| Réseau | degré entrant, PageRank, ratio entrant/sortant dans le graphe des transferts | comptes collecteurs |

**La règle d'or** : une variable de l'opération *t* n'utilise que ce qui était connu avant *t*. Concrètement :

* les compteurs glissants utilisent `rolling(..., closed="left")`, qui exclut l'opération courante ;
* les moyennes passées utilisent `shift()` avant `expanding()` ;
* le graphe est construit sur la période d'apprentissage seulement, puis figé ;
* les colonnes connues après l'opération (`new_balance_sender`) sont interdites, et une assertion le vérifie dans `src/models/train.py`.

Un test automatique (`tests/test_projet.py::test_pas_de_fuite_temporelle`) recalcule les variables après avoir supprimé les opérations futures et vérifie que rien ne change. Ce test a d'ailleurs trouvé un vrai défaut pendant le développement : les compteurs glissants étaient réalignés dans un ordre de groupes différent de celui de pandas, si bien que certaines opérations recevaient les compteurs d'un autre compte. Une fois corrigé, la PR-AUC de la régression logistique est passée de 0,59 à 0,70. C'est l'argument le plus concret pour écrire des tests sur un projet de données.

## 7. Découper dans le temps

Code : `src/models/train.py::decouper`.

| Période | Dates | Usage |
|---|---|---|
| Apprentissage | 1er janvier au 7 février | estimer les modèles |
| Validation | 8 au 17 février | comparer, régler, fixer le seuil |
| Test | 18 au 28 février | mesure finale, utilisée une seule fois |

Un découpage aléatoire placerait des opérations de fin février dans l'apprentissage et des opérations de janvier dans le test : le modèle apprendrait des fraudes futures, et le score serait trop optimiste. En production, on prédit toujours l'avenir à partir du passé ; l'évaluation doit reproduire cette situation.

## 8. Poser un modèle de référence économétrique

Bibliothèque : **statsmodels**. Code : `src/analysis/stats.py::logit_econometrique`.

Avant l'apprentissage automatique, une régression logistique classique sur dix variables fournit des **rapports de cotes** avec intervalles de confiance et p-valeurs. C'est la lecture attendue dans un mémoire de gestion : « toutes choses égales par ailleurs, une opération depuis un appareil apparu depuis moins d'un jour multiplie les cotes de fraude par environ 22 ». Le pseudo-R² de McFadden (0,45) indique un bon pouvoir explicatif pour ce type de modèle.

Ce modèle sert de référence : un modèle plus complexe doit faire nettement mieux pour justifier sa perte de lisibilité.

## 9. Comparer les modèles d'apprentissage

Bibliothèques : **scikit-learn**, **xgboost**, **lightgbm**. Notebook : `02_variables_et_modelisation.ipynb`.

Huit approches sont comparées sur la période de validation, du plus simple au plus complexe :

1. modèle naïf (classe majoritaire), plancher absolu ;
2. règles actuelles de l'établissement ;
3. régression logistique, avec standardisation et encodage one-hot dans un `Pipeline` ;
4. régression logistique avec SMOTE ;
5. forêt aléatoire ;
6. XGBoost ;
7. LightGBM ;
8. Isolation Forest, sans étiquettes.

**La métrique principale est la PR-AUC** (aire sous la courbe précision-rappel). Avec 99 % d'opérations légitimes, la ROC-AUC dépasse 0,98 pour presque tous les modèles et ne les départage plus ; la PR-AUC, elle, sépare nettement une régression logistique (0,70) d'un LightGBM (0,91). On suit aussi le rappel à précision fixée (80 %), plus parlant pour un responsable fraude.

Les modèles sont utilisés dans des `Pipeline` scikit-learn : la standardisation et l'encodage sont appris sur l'apprentissage seulement, puis appliqués à la validation, ce qui évite une autre forme de fuite.

## 10. Traiter le déséquilibre des classes

Bibliothèque : **imbalanced-learn**.

Trois techniques sont mises en œuvre :

* pondération des classes (`class_weight="balanced"`, `scale_pos_weight`) : la plus simple, souvent suffisante pour les arbres ;
* suréchantillonnage synthétique SMOTE, dans un pipeline `imblearn` pour qu'il ne s'applique qu'à l'apprentissage ;
* déplacement du seuil de décision (étape 12), qui est en pratique le levier le plus efficace.

On ne rééquilibre **jamais** les données de validation ou de test : elles doivent refléter la réalité.

## 11. Régler les hyperparamètres

Bibliothèque : **optuna**. Code : `src/models/train.py::regler_lightgbm`.

Optuna mène une recherche bayésienne (algorithme TPE) : chaque essai tient compte des précédents, ce qui converge plus vite qu'une grille. Trente essais sur sept hyperparamètres de LightGBM, jugés sur la PR-AUC de validation.

La stabilité est ensuite vérifiée par validation croisée temporelle (`TimeSeriesSplit`, quatre plis). Un écart-type faible entre plis rassure sur le fait que le bon score n'est pas dû à une période particulière.

## 12. Choisir le seuil par le coût

Code : `src/models/evaluate.py::cout_par_seuil`. Notebook : `03_decision_explicabilite_gouvernance.ipynb`.

Un modèle produit un score entre 0 et 1. La décision dépend d'un seuil, et le seuil de 0,5 n'a aucune justification économique. Pour chaque seuil possible :

```
coût total = nombre d'alertes × coût d'une revue (2 500 XOF)
           + montant des fraudes non arrêtées
```

Le seuil qui minimise ce coût sur la validation est retenu, puis appliqué sans modification au test. Il est très bas, parce qu'une fraude ratée coûte bien plus cher qu'une alerte. Les hypothèses de coût sont des paramètres de `src/config.py` : les modifier et observer le déplacement du seuil est un bon exercice d'analyse de sensibilité.

## 13. Évaluer sur le test

Bibliothèques : **scikit-learn**, **statsmodels**, **numpy**.

La période de test n'est utilisée qu'une fois, à la fin. On rapporte :

* PR-AUC avec intervalle de confiance à 95 % par bootstrap (500 rééchantillonnages) ;
* matrice de confusion au seuil retenu ;
* alertes par jour, à comparer à la capacité de la cellule fraude ;
* part du montant frauduleux arrêtée, en XOF : c'est le chiffre que retient un comité des risques ;
* test de **McNemar** entre le modèle et les règles actuelles, pour s'assurer que l'écart n'est pas dû au hasard ;
* rappel par scénario de fraude, pour savoir ce que le modèle rate.

Les résultats chiffrés sont dans le `README.md` et dans `reports/metrics.json`.

## 14. Expliquer les décisions

Bibliothèque : **shap**. Code : `src/models/explain.py`.

Les valeurs de Shapley décomposent chaque score en contributions des variables. Deux usages :

* **global** : quelles variables pèsent le plus sur l'ensemble des décisions (graphique *beeswarm*) ;
* **local** : les cinq raisons d'une alerte précise, que l'analyste lit avant de décider et que l'auditeur peut vérifier.

C'est ce qui rend le modèle défendable devant un superviseur ou un client qui conteste un blocage.

## 15. Vérifier l'équité et la stabilité

Code : `src/models/evaluate.py::performance_par_groupe`, `src/analysis/stats.py::psi`.

* **Équité** : rappel, précision et taux d'alerte par pays et par niveau KYC. Dans ce projet, les clients KYC 1 subissent davantage d'alertes injustifiées. Pour une politique d'inclusion financière, c'est un coût à mesurer et à corriger.
* **Stabilité** : le PSI (Population Stability Index) compare la distribution de chaque variable entre apprentissage et test. Repères usuels : moins de 0,1 stable, 0,1 à 0,25 à surveiller, au-delà dérive importante. La variable `minutes_since_last_credit` dérive par effet de démarrage de l'historique, pas par changement de comportement ; il faut savoir distinguer les deux avant d'alerter.

## 16. Industrialiser : tests, pipeline, sauvegarde

Bibliothèques : **pytest**, **joblib**.

* `pytest` lance huit tests : reproductibilité du simulateur, cohérence des soldes, nettoyage, absence de fuite, colonnes interdites, métriques, fonction de coût.
* `python -m src.pipeline` exécute tout le projet en une commande et écrit `reports/metrics.json` et les figures.
* Le modèle final, réentraîné sur apprentissage et validation, est sauvegardé avec son seuil et la liste de ses variables dans `models/lightgbm_fraude.joblib`.
* Le `Makefile` regroupe les commandes : `make tout`.

## 17. Versionner avec Git et GitHub

Première fois, sur votre ordinateur :

```bash
git clone https://github.com/maikarfi/mon-projet-ml.git
cd mon-projet-ml
conda env create -f environment.yml && conda activate fraude-uemoa
make tout            # ou : python -m src.data.generate_dataset ; pytest ; python -m src.pipeline
```

Pour enregistrer vos modifications :

```bash
git status                      # ce qui a changé
git add src/ notebooks/ docs/   # ce que l'on veut enregistrer
git commit -m "Ajoute la variable de vitesse de retrait"
git push                        # envoie sur GitHub
```

Bonnes pratiques appliquées ici : les données volumineuses et les modèles ne sont pas versionnés (`.gitignore`) mais régénérables ; aucune clé d'API ni fichier `kaggle.json` dans le dépôt ; un commit par changement cohérent, avec un message qui dit ce qu'il fait.

## 18. Réutiliser le projet dans la thèse

Le projet fournit une base pour un chapitre empirique sur la gouvernance des risques cyber dans les paiements interopérables de l'UEMOA.

* **Hypothèses testables** : l'interopérabilité accroît l'exposition à l'ingénierie sociale ; le partage d'indicateurs sur les bénéficiaires entre établissements réduit les pertes ; un dispositif fondé sur des règles de montant laisse passer l'essentiel de la fraude.
* **Variables de gouvernance** : capacité de la cellule fraude, coût d'une alerte, seuil d'appétence au risque, exigences d'explicabilité.
* **Validation externe** : rejouer la démarche sur PaySim, puis sur des données d'établissement anonymisées si une convention le permet.
* **Limites à discuter** : données simulées, étiquettes supposées complètes alors que beaucoup de fraudes ne sont jamais déclarées, boucle de rétroaction (une fraude bloquée n'est plus observée), adaptation des fraudeurs au modèle.

---

## Annexe : bibliothèques utilisées

| Bibliothèque | Rôle dans le projet | Où |
|---|---|---|
| numpy | calcul vectoriel, simulation aléatoire | partout |
| pandas | chargement, nettoyage, fenêtres glissantes, fusions temporelles (`merge_asof`) | `src/data`, `src/features` |
| pyarrow | lecture et écriture Parquet | `src/data` |
| scipy | tests de Mann-Whitney, Shapiro-Wilk, khi-deux | `src/analysis/stats.py` |
| statsmodels | régression logistique économétrique, test de McNemar | `src/analysis`, `src/models/evaluate.py` |
| matplotlib | graphiques de base | `src/viz/plots.py` |
| seaborn | graphiques statistiques (violons, cartes de chaleur) | `src/viz/plots.py` |
| plotly | graphique interactif HTML | `src/viz/plots.py` |
| networkx | graphe des transferts, PageRank, degrés | `src/features`, `src/viz` |
| scikit-learn | pipelines, régression logistique, forêt aléatoire, Isolation Forest, métriques, validation croisée temporelle, calibration | `src/models` |
| imbalanced-learn | SMOTE dans un pipeline | `src/models/train.py` |
| xgboost | gradient boosting | `src/models/train.py` |
| lightgbm | gradient boosting, modèle retenu | `src/models/train.py` |
| optuna | réglage bayésien des hyperparamètres | `src/models/train.py` |
| shap | explicabilité globale et locale | `src/models/explain.py` |
| joblib | sauvegarde du modèle | `src/pipeline.py` |
| nbformat, nbconvert | génération et exécution des notebooks | `tools/` |
| pytest | tests automatiques | `tests/` |
