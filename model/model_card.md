# Model Card — Prédiction du Churn Client (Telco)

*Suivant le format proposé par Mitchell et al., « Model Cards for Model Reporting », FAccT 2019.*

Une model card est une documentation standardisée courte, accompagnant un modèle publié, qui résume
son usage prévu, ses données d'entraînement, ses performances (globales et par sous-groupe) et ses
limites connues. Elle est devenue un standard car elle force la transparence sur les conditions de
validité d'un modèle **avant** son déploiement — évitant qu'il soit réutilisé hors de son contexte
d'origine (nouvelle population, nouvel usage) sans vérification préalable.

## 1. Détails du modèle

- **Développeur** : Issiaka223 — Projet capstone, Master IA, Supervised Learning.
- **Date** : 05/08/2026.
- **Type** : `RandomForestClassifier` (scikit-learn), optimisé via Optuna, encapsulé dans un
  `Pipeline` (imputation, encodage one-hot, standardisation), puis calibré avec
  `CalibratedClassifierCV` (méthode isotonique, 5-fold).
- **Hyperparamètres finaux** : `n_estimators=400`, `max_depth=5`, `min_samples_split=14`,
  `min_samples_leaf=10`, `max_features=0.5`, `class_weight=balanced_subsample`, `criterion=entropy`.
- **Version** : 1.0.0.
- **Licence des données** : dataset IBM Sample (Telco Customer Churn), usage pédagogique.

## 2. Usage prévu

- **Usage principal** : scorer chaque client actif d'un opérateur télécom fictif avec une probabilité
  de résiliation, afin de prioriser les campagnes de rétention du service marketing.
- **Utilisateurs visés** : équipe marketing / CRM (via l'API), data scientists (maintenance du modèle).
- **Hors périmètre** : ce modèle ne doit **pas** être utilisé pour des décisions individuelles
  automatisées ayant un impact direct sur le client (ex. résiliation forcée, tarification différenciée)
  sans supervision humaine, ni appliqué tel quel à une autre population/marché sans ré-évaluation.

## 3. Données d'entraînement

- **Source** : Telco Customer Churn (IBM Sample, via Kaggle `blastchar/telco-customer-churn`).
- **Taille** : 7 043 clients, 20 features brutes + 3 features dérivées (`nb_services`,
  `charges_par_mois_anciennete`, `tenure_bucket`).
- **Split** : 80 % train (5 634) / 20 % test (1 409), stratifié sur `Churn`, `random_state=42`.
- **Déséquilibre** : ~26,5 % de churn dans le train et le test (stratification vérifiée).
- **Valeurs manquantes** : 11 valeurs vides dans `TotalCharges` (clients avec `tenure=0`), imputées
  par la médiane (apprise sur le train uniquement).

## 4. Performance (jeu de test, seuil de décision = 0.10)

| Métrique | Valeur |
|---|---|
| F1-score | 0.548 |
| Recall (rappel) | 0.968 |
| Précision | 0.383 |
| ROC-AUC | 0.845 |
| Accuracy | 0.577 |

Le seuil de 0.10 (au lieu de 0.5) est un choix **métier**, pas statistique : il maximise le recall
pour minimiser le coût des churners manqués (voir rapport, Mission 4). Il dégrade volontairement
l'accuracy et la précision au profit du rappel.

### Performance par sous-groupe (fairness)

| Sous-groupe | n | F1 | Recall | Précision | Taux réel de churn |
|---|---|---|---|---|---|
| Genre = Female | 687 | 0.568 | 0.974 | 0.401 | 0.281 |
| Genre = Male | 722 | 0.529 | 0.961 | 0.365 | 0.251 |
| Senior = Non | 1187 | 0.513 | 0.960 | 0.350 | 0.233 |
| Senior = Oui | 222 | 0.676 | 0.990 | 0.513 | 0.441 |

Le modèle est globalement homogène entre genres (écart de F1 ~0.04). L'écart est plus marqué entre
seniors et non-seniors, mais il reflète principalement un taux de churn réel très différent entre ces
groupes (44,1 % vs 23,3 %) plutôt qu'un biais du modèle — le recall reste élevé et cohérent (>0.96)
dans les deux groupes. Une analyse de fairness plus poussée (demographic parity, equalized odds,
voir rapport §Questions de réflexion) serait nécessaire avant tout déploiement à grande échelle.

## 5. Limites connues

- **Dataset statique** : une seule capture temporelle, pas de série temporelle par client — la
  stationnarité (comportements de demain = comportements d'hier) est une hypothèse non vérifiable ici.
- **Features limitées** : pas de signal comportemental fin (usage réel, interactions support, NPS),
  ce qui limite la détection de certains churners atypiques (voir analyse d'erreurs, Mission 3).
- **Calibration isotonique** : plus flexible que Platt mais plus sensible au sur-apprentissage sur
  petits échantillons — à surveiller si le volume de données change fortement.
- **Précision faible au seuil opérationnel** (0.38) : ~62 % des clients ciblés par une offre de
  rétention ne sont en réalité pas des churners. Acceptable au vu du ratio de coûts définis, mais à
  réévaluer si le coût réel d'une offre de rétention augmente.

## 6. Recommandations

- Réévaluer/ré-entraîner le modèle trimestriellement ou en cas de dérive détectée (voir
  `README.md §8 — Monitoring`).
- Recalibrer les coûts métier (FN/FP) avec les équipes marketing/finance avant mise en production
  réelle — les valeurs utilisées ici (380 €/30 €) sont des estimations pédagogiques.
- Compléter par une évaluation de fairness formelle (demographic parity, equalized odds) si le
  modèle est déployé à grande échelle sur une population réelle.
