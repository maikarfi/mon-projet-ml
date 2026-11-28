# Dictionnaire des données

Fichier : `data/raw/transactions_uemoa.parquet` (régénéré par `python -m src.data.generate_dataset`).
Échantillon versionné : `data/sample/transactions_uemoa_echantillon.csv` (10 000 lignes).

Période couverte : du 1er janvier au 28 février 2026, environ 308 000 opérations, 20 000 clients, huit pays de l'UEMOA, montants en francs CFA (XOF). Les données sont **simulées** : aucune donnée réelle de client ou d'établissement n'est utilisée.

## Colonnes

| Colonne | Type | Description | Disponible au moment de la décision ? |
|---|---|---|---|
| `transaction_id` | texte | Identifiant unique de l'opération | identifiant, exclu du modèle |
| `timestamp` | date-heure | Date et heure de l'opération | oui |
| `tx_type` | catégorie | `CASH_IN`, `CASH_OUT`, `TRANSFERT_P2P`, `PAIEMENT_MARCHAND`, `PAIEMENT_FACTURE`, `ACHAT_CREDIT`, `VIREMENT_INTEROP` | oui |
| `channel` | catégorie | `APP`, `USSD`, `WEB`, `AGENT` | oui |
| `amount_xof` | réel | Montant en XOF | oui |
| `sender_id` | texte | Compte qui initie l'opération | identifiant, exclu du modèle |
| `sender_country` | catégorie | Pays du compte émetteur (SN, CI, ML, BF, NE, BJ, TG, GW) | oui |
| `sender_issuer_type` | catégorie | Type d'établissement teneur du compte : `EME`, `BANQUE`, `IMF` | oui |
| `sender_kyc_level` | entier | Niveau de connaissance client (1 à 3), qui fixe le plafond par opération | oui |
| `sender_account_age_days` | réel | Ancienneté du compte émetteur en jours | oui |
| `old_balance_sender` | réel | Solde de l'émetteur avant l'opération | oui |
| `new_balance_sender` | réel | Solde de l'émetteur après l'opération | **non, fuite** |
| `receiver_id` | texte | Bénéficiaire : client, agent (`A…`), marchand (`M…`), facturier (`B…`) ou opérateur | identifiant, exclu |
| `receiver_type` | catégorie | `CLIENT`, `AGENT`, `MARCHAND`, `FACTURIER`, `OPERATEUR` | oui |
| `receiver_country` | catégorie | Pays du bénéficiaire | oui |
| `receiver_account_age_days` | réel | Ancienneté du compte bénéficiaire (clients seulement) | oui |
| `old_balance_receiver` | réel | Solde du bénéficiaire avant l'opération (clients seulement) | non utilisé |
| `new_balance_receiver` | réel | Solde du bénéficiaire après l'opération | **non, fuite** |
| `is_interop` | 0/1 | Virement passé par la plateforme interopérable | oui |
| `is_cross_border` | 0/1 | Bénéficiaire dans un autre pays de l'Union | oui |
| `device_id` | texte | Identifiant du téléphone utilisé | sert à calculer des variables |
| `days_since_sim_swap` | réel | Jours depuis le dernier changement de carte SIM connu (vide si aucun ou information absente) | oui, si l'opérateur la partage |
| `distance_from_home_km` | réel | Distance entre le lieu de l'opération et la zone habituelle du client | oui |
| `flagged_by_rules` | 0/1 | Alerte du moteur de règles existant (montant au-delà de 95 % du plafond KYC ou de 1,5 M XOF) | oui, point de comparaison |
| `is_fraud` | 0/1 | **Cible** : opération frauduleuse | à prédire |
| `fraud_scenario` | catégorie | Scénario de simulation | **non, fuite** ; sert à l'analyse des erreurs |

## Les scénarios simulés

| Scénario | Mécanisme | Signaux attendus | Difficulté |
|---|---|---|---|
| `ATO_SIM_SWAP` | Le fraudeur obtient un duplicata de la SIM de la victime, se connecte depuis un nouveau téléphone et vide le portefeuille en plusieurs virements vers des mules | SIM changée récemment, appareil récent, nouveaux bénéficiaires, part élevée du solde | moyenne |
| `INGENIERIE_SOCIALE` | La victime envoie elle-même l'argent après un appel ou un message trompeur (faux dépôt, faux agent, faux gain) | Bénéficiaire récent recevant de nombreux expéditeurs inconnus, montant inhabituel | élevée : la victime utilise son téléphone et son code |
| `STRUCTURATION` | Dépôts fractionnés juste sous le plafond KYC 1 pour échapper aux règles | Montants entre 85 % et 100 % du plafond, répétés sur 24 h | faible pour un modèle, forte pour des règles à seuil |
| `RETRAIT_MULE` | Les comptes mules retirent les fonds chez un agent peu après les avoir reçus | Retrait qui suit de près un crédit, compte collecteur | moyenne |

Le simulateur ajoute aussi des comportements légitimes qui ressemblent à de la fraude, sans quoi l'exercice serait trop facile : clients qui changent de téléphone et de SIM, comptes ouverts pendant la période, retraits rapides après un transfert familial, petits commerçants qui déposent près du plafond, gros paiements ponctuels à un inconnu (loyer, scolarité), opérations en déplacement.

## Défauts de qualité volontaires

| Défaut | Fréquence | Traitement dans `src/data/clean.py` |
|---|---|---|
| Lignes dupliquées | 0,1 % | suppression |
| Montants nuls | 0,04 % | suppression (erreurs techniques) |
| Codes pays en minuscules | 0,3 % | mise en majuscules |
| Appareil manquant | 1,5 % | valeur `INCONNU` et indicatrice `device_missing` |
| Ancienneté manquante | 0,8 % | médiane par niveau KYC et indicatrice |
| Distance manquante | 1 % | médiane et indicatrice |
| Information SIM absente | environ 99 % | absence normale, traitée par `sim_swap_known` |

## Jeux de données réels pour aller plus loin

Le simulateur s'inspire de **PaySim**, simulateur de mobile money construit par E. A. Lopez-Rojas, A. Elmir et S. Axelsson (EMSS 2016) à partir d'un mois de journaux d'un service de mobile money opéré dans un pays africain. La version publique sur Kaggle (`ealaxi/paysim1`) compte environ 6,3 millions d'opérations sur 744 pas horaires, avec 0,13 % de fraudes concentrées sur les types `TRANSFER` et `CASH_OUT`. Elle se prête bien à une validation externe de la démarche :

```bash
pip install kaggle               # nécessite un compte Kaggle et le fichier kaggle.json
kaggle datasets download -d ealaxi/paysim1 -p data/external --unzip
```

Deux autres jeux classiques peuvent servir de comparaison : *Credit Card Fraud Detection* (ULB, Kaggle, transactions par carte européennes avec variables anonymisées par ACP) et *IEEE-CIS Fraud Detection* (compétition Kaggle 2019 sur des paiements en ligne).
