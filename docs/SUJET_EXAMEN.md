# Sujet d'examen type : détection de la fraude dans les paiements mobiles de l'UEMOA

*Épreuve sur projet, durée conseillée : 6 heures (ou devoir maison d'une semaine). Documents et Internet autorisés, assistants d'IA autorisés à condition d'en déclarer l'usage. Barème sur 100 points.*

Ce sujet reprend la structure habituelle des épreuves de projet des masters en science des données (questions de cours, analyse, modélisation, décision, éthique, synthèse managériale), avec une extension de niveau doctoral. Ce n'est pas un sujet officiel de Walsh ni d'une autre école : c'est un entraînement construit sur le jeu de données de ce dépôt.

## Contexte

Un établissement de monnaie électronique opère dans les huit pays de l'UEMOA. Ses clients effectuent dépôts, retraits, transferts, paiements marchands et virements interopérables. Le moteur de règles actuel bloque les opérations dont le montant dépasse 95 % du plafond KYC du client. La direction des risques constate que les pertes augmentent et que les clients se plaignent de blocages injustifiés. Elle vous confie le fichier `transactions_uemoa.parquet` (deux mois d'opérations, dictionnaire dans `docs/DICTIONNAIRE_DONNEES.md`).

Votre livrable comprend un notebook exécuté de bout en bout et une note de synthèse de deux pages destinée au comité des risques.

## Partie A. Questions de cours (10 points)

1. Pourquoi l'exactitude (*accuracy*) est-elle une mauvaise métrique pour ce problème ? Donnez la valeur obtenue par un modèle qui déclare toutes les opérations légitimes. (2 pts)
2. Définissez la précision et le rappel. Lequel privilégier quand une fraude non arrêtée coûte 40 fois plus cher qu'une fausse alerte ? (2 pts)
3. Qu'est-ce qu'une fuite d'information (*data leakage*) ? Citez deux colonnes du fichier qui en provoqueraient une. (3 pts)
4. Expliquez pourquoi un découpage aléatoire apprentissage/test est inadapté ici et proposez une alternative. (3 pts)

## Partie B. Préparation et analyse exploratoire (20 points)

5. Dressez un état des lieux de la qualité des données : doublons, valeurs manquantes, valeurs aberrantes, incohérences de codage. Pour chaque colonne incomplète, dites si l'absence est structurelle, informative ou due à un défaut de collecte, et justifiez le traitement retenu. (6 pts)
6. Produisez au moins quatre visualisations pertinentes (matplotlib, seaborn ou plotly), dont une carte de chaleur jour × heure du taux de fraude et une représentation en graphe des transferts frauduleux (networkx). Commentez chacune en deux phrases. (6 pts)
7. Testez l'hypothèse selon laquelle les montants frauduleux sont plus élevés que les montants légitimes. Justifiez le choix du test, vérifiez ses conditions et donnez une taille d'effet. (4 pts)
8. Mesurez l'association entre le type d'opération et la fraude (khi-deux et V de Cramér). Commentez la différence entre significativité statistique et importance pratique. (4 pts)

## Partie C. Variables et modélisation (25 points)

9. Construisez au moins dix variables comportementales calculées **uniquement à partir du passé** de chaque compte (fréquence sur une heure et sur 24 heures, écart au montant habituel, nouvel appareil, nouveau bénéficiaire, délai depuis le dernier crédit reçu, etc.). Écrivez un test automatique qui prouve l'absence de fuite. (8 pts)
10. Estimez une régression logistique avec statsmodels sur une dizaine de variables. Présentez les rapports de cotes et leurs intervalles de confiance, et interprétez trois d'entre eux en langage de gestion. (5 pts)
11. Comparez au moins quatre modèles de scikit-learn, XGBoost ou LightGBM sur une période de validation, en traitant le déséquilibre de deux manières différentes (pondération des classes, SMOTE). Présentez un tableau PR-AUC, ROC-AUC, précision, rappel et temps de calcul. (8 pts)
12. Réglez les hyperparamètres du meilleur modèle avec Optuna et vérifiez la stabilité du résultat par validation croisée temporelle (`TimeSeriesSplit`). (4 pts)

## Partie D. Évaluation et décision (20 points)

13. En supposant qu'une alerte coûte 2 500 XOF de temps d'analyste et qu'une fraude non arrêtée coûte son montant, déterminez le seuil de décision qui minimise le coût total sur la période de validation. Tracez la courbe de coût. (6 pts)
14. Appliquez ce seuil à la période de test. Donnez la matrice de confusion, le nombre d'alertes par jour, la part du montant frauduleux arrêtée, et un intervalle de confiance à 95 % de la PR-AUC par bootstrap. (6 pts)
15. Comparez votre modèle au moteur de règles avec un test de McNemar. Formulez H0 et concluez. (4 pts)
16. Analysez le rappel par scénario de fraude. Quel scénario résiste le mieux au modèle et pourquoi ? (4 pts)

## Partie E. Explicabilité, équité, gouvernance (15 points)

17. Avec SHAP, présentez l'importance globale des variables, puis les cinq raisons d'une alerte précise, sous une forme lisible par un analyste fraude. (5 pts)
18. Comparez le taux d'alerte, la précision et le rappel par pays et par niveau KYC. Un groupe supporte-t-il davantage de blocages injustifiés ? Quelles conséquences pour l'inclusion financière, et quelles mesures proposez-vous ? (5 pts)
19. Calculez l'indice de stabilité de population (PSI) des principales variables entre apprentissage et test. Interprétez toute dérive en distinguant changement de comportement et artefact de calcul. (3 pts)
20. Citez trois exigences de gouvernance à respecter avant la mise en production (documentation, revue indépendante, suivi, droit de contestation, protection des données). (2 pts)

## Partie F. Note au comité des risques (10 points)

21. En deux pages, sans jargon technique : le problème, la solution proposée, les gains chiffrés en XOF, les risques résiduels, les conditions de mise en production et le dispositif de suivi. (10 pts)

## Extension de niveau doctoral (hors barème)

Pour un mémoire de DBA ou une thèse sur la gouvernance des risques cyber dans les paiements interopérables :

* Formulez une question de recherche et deux hypothèses testables à partir de ce jeu de données, par exemple : *H1 : l'interopérabilité des paiements instantanés augmente l'exposition à la fraude par ingénierie sociale ; H2 : le partage inter-établissements d'indicateurs sur les comptes bénéficiaires réduit significativement les pertes.*
* Concevez un protocole de validation externe sur PaySim et discutez la validité externe d'un résultat obtenu sur données simulées.
* Analysez les arbitrages entre performance, explicabilité et équité sous l'angle de la gouvernance (lignes de défense, appétence au risque, exigences du superviseur).
* Discutez les limites : étiquettes incomplètes (fraudes non déclarées), boucle de rétroaction (les fraudes bloquées ne sont plus observées), adaptation des fraudeurs.

## Éléments de corrigé

Les réponses détaillées figurent dans les trois notebooks du dossier `notebooks/` et dans `docs/GUIDE_PAS_A_PAS.md`. Repères :

* Question 1 : un modèle « tout légitime » obtient environ 99 % d'exactitude et un rappel nul.
* Question 3 : `new_balance_sender`, `new_balance_receiver`, `fraud_scenario`, et tout agrégat par compte calculé sur la période entière.
* Question 7 : Mann-Whitney unilatéral, après rejet de la normalité (Shapiro-Wilk sur le log du montant) ; taille d'effet par corrélation rang-bisériale.
* Question 13 : le seuil optimal est très inférieur à 0,5, parce que le coût d'une fraude ratée dépasse de loin celui d'une alerte.
* Question 16 : l'ingénierie sociale, car la victime agit elle-même depuis son appareil habituel ; seul le profil du bénéficiaire la trahit.
* Question 18 : les clients KYC 1 reçoivent proportionnellement plus d'alertes, avec une précision plus faible.
* Question 19 : `minutes_since_last_credit` dérive par effet de démarrage de l'historique, pas par changement de comportement.
