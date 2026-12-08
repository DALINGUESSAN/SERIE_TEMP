# Détection d'anomalies contextuelles par séries temporelles

Mini-projet exploratoire sur le dataset Kaggle *Store Sales — Time Series Forecasting*
(Corporación Favorita, Équateur), construit pour explorer une approche "séries temporelles"
à la détection d'anomalies — en préparation d'une candidature de stage sur un sujet similaire
appliqué à des données comptables.

## Objectif

Les approches tabulaires de détection d'anomalies scorent chaque observation isolément et
ratent les anomalies *contextuelles* (une valeur normale en soi, mais anormale compte tenu
de l'historique de la série). Ce projet teste si une modélisation ARIMA/SARIMA par série
(magasin × famille de produit), combinée à l'intervalle de confiance de prévision, permet
de détecter ce type d'anomalies, et mesure la fiabilité de cette approche selon la qualité
du modèle sous-jacent.

## Démarche (4 phases)

**1. EDA & construction des séries** — agrégation mensuelle par (magasin, famille), soit
1782 séries. Exclusion du dernier mois (incomplet dans le dataset source).

**2. Baseline validée** — sur 4 séries variées, modélisation SARIMA complète (ACF/PACF,
test ADF, `auto.arima`, validation des résidus par test de Ljung-Box). 100% de résidus
blancs sur l'échantillon de validation.

**3. Passage à l'échelle** — même méthodologie appliquée automatiquement sur un échantillon
de 100 séries :
- **83%** des modèles obtiennent des résidus blancs
- **36%** présentent une vraie composante saisonnière (concentrée sur les familles
  alimentaires : GROCERY, DAIRY, SEAFOOD)
- Les familles les plus difficiles à modéliser (CELEBRATION, PRODUCE, LINGERIE,
  BEVERAGES...) partagent un profil irrégulier/épisodique plutôt que saisonnier.

**4. Protocole d'évaluation de la détection** — injection d'anomalies synthétiques
(pic, absence) sur une fenêtre glissante de 12 mois, test contre l'intervalle de
prévision à 95% :

| Scénario | Séries bien modélisées | Séries mal modélisées |
|---|---|---|
| Faux positifs (contrôle) | 2,1% | 4,2% |
| Pic +50% | **95,8%** | **27,1%** |
| Pic +100% | 100% | 89,6% |
| Pic +200%/+400% | 100% | 100% |
| Absence totale | 100% | 100% |

**Résultat clé** : la qualité de la modélisation univariée conditionne directement la
fiabilité de la détection sur les anomalies modérées — un argument pour explorer des
approches plus robustes (modèles multivariés, modèles de fondation) sur les familles
difficiles à modéliser en univarié.

## Stack

R, `forecast` (auto.arima), `urca`/`tseries` (tests de racine unité), `tidyverse`, Quarto.

## Pour aller plus loin

- Modèles multivariés (VAR/cointégration) pour capter les dépendances entre séries
  corrélées.
- Comparaison avec un modèle de fondation en zero-shot (Chronos, TimesFM).
- Protocole d'évaluation étendu à l'ensemble des 1782 séries.