# Décisions figées

## Environnement
- **Python** : 3.12.2 (local), versions pinnées dans `requirements.txt`
- **Reproductibilité finale** : Docker (phase 3, à faire)

## Données — identifiants StatsBomb (vérifiés le 6 décembre 2026)
| Compétition | Saison | competition_id | season_id |
|---|---|---|---|
| La Liga | 2015/2016 | 11 | 27 |
| Premier League | 2015/2016 | 2 | 27 |
| Serie A | 2015/2016 | 12 | 27 |
| Ligue 1 | 2015/2016 | 7 | 27 |

## Indicateurs
- **PPDA** : définition classique, **sans** les événements « pression ». Formule figée dans `docs/indicateurs.md` (v1.1).
- **Seuil de passe longue** : `LONG_PASS_MIN_LENGTH = 35.0` unités StatsBomb (~32 mètres, Q84 global), retenu par **convention** (contrairement au seuil gardien `40.0` issu d'un creux bimodal observé).
- **PPDA : variante de diagnostic** : `compute_ppda(..., include_pressures=True)` n'est **pas** l'indicateur officiel ; elle sert seulement à comparer les classements (`python -m src.indicators.audit_ppda`).
- **xG StatsBomb temporaire** : les indicateurs de création/finition et de transition (#12, #13, #14) utilisent temporairement la colonne native `shot_statsbomb_xg` (hors penaltys) en attendant l'entraînement et l'intégration de notre modèle xG interne sur les 4 championnats (`all_matches.parquet`).

## Protocole expérimental et match de démo
- **Règle par match (anti-fuite)** : pour toute analyse ou prédiction d'un match à une date $D$, seuls les matchs strictement antérieurs (`match_date < D`) sont autorisés (`src/common/history.py::get_previous_matches`).
- **Coupure globale entraînement / test** : une seule date calendaire pour les 4 ligues = date du dernier match de la **journée 28 de La Liga**, soit le **2016-03-07**. `train` = matchs joués jusqu'à cette date (inclus) ; `test` = matchs après (Liga J29 à J38) ; le match de démo est exclu de l'entraînement **et** des statistiques de test (`src/common/splits.py`). Les réglages des modèles (hyperparamètres) se font par validation croisée **sur `train` uniquement**.
- **Match de démo** : Clásico J31 de La Liga 2015/2016 — **FC Barcelona vs Real Madrid** (`match_id=267533`, disputé le `2016-04-02`).

## Coordonnées StatsBomb
- **Référentiel** : coordonnées normalisées par équipe. Pour chaque événement, `x = 0` est le but de l'équipe qui fait l'action, `x = 120` est le but adverse. **Pas d'inversion à faire entre 1re et 2e mi-temps.**
- **Vérifié le 6 décembre 2026** sur le Clásico J31 (`match_id=267533`) : les `x` moyens des joueurs (Messi, Busquets, Modrić, Kroos) et du gardien sont stables entre les deux mi-temps.
- **Conséquence pour les indicateurs croisés** (PPDA, field tilt, etc.) : quand on utilise les événements de l'adversaire dans notre repère, il faut **inverser** les `x` : `x_nous = 120 - x_adversaire`.
- **Conséquence pour les indicateurs d'une seule équipe** : aucun ajustement, on utilise `x` tel quel.