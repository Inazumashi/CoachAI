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
- **PPDA** : définition classique, **sans** les événements « pression ». Formule figée dans `docs/indicateurs.md` (v1.2, définition inchangée depuis la v1.1).
- **Seuil de passe longue** : `LONG_PASS_MIN_LENGTH = 35.0` unités StatsBomb (~32 mètres, Q84 global), retenu par **convention** (contrairement au seuil gardien `40.0` issu d'un creux bimodal observé).
- **PPDA : variante de diagnostic** : `compute_ppda(..., include_pressures=True)` n'est **pas** l'indicateur officiel ; elle sert seulement à comparer les classements (`python -m src.indicators.audit_ppda`).
- **xG maison intégré (Partie 2, étape 2.7)** : les indicateurs de création/finition et de transition (#12, #13, #14 : `xg_generated`, `xg_per_shot`, `xg_conceded`) portent désormais le **xG maison** (`logreg`, hors pénaltys). Les colonnes StatsBomb (`xg_sb_generated`, `xg_sb_per_shot`, `xg_sb_conceded`) sont conservées côte à côte comme référence externe.

## Protocole expérimental et match de démo
- **Règle par match (anti-fuite)** : pour toute analyse ou prédiction d'un match à une date $D$, seuls les matchs strictement antérieurs (`match_date < D`) sont autorisés (`src/common/history.py::get_previous_matches`).
- **Coupure globale entraînement / test** : une seule date calendaire pour les 4 ligues = date du dernier match de la **journée 28 de La Liga**, soit le **2016-03-07**. `train` = matchs joués jusqu'à cette date (inclus) ; `test` = matchs après (Liga J29 à J38) ; le match de démo est exclu de l'entraînement **et** des statistiques de test (`src/common/splits.py`). Les réglages des modèles (hyperparamètres) se font par validation croisée **sur `train` uniquement**.
- **Match de démo** : Clásico J31 de La Liga 2015/2016 — **FC Barcelona vs Real Madrid** (`match_id=267533`, disputé le `2016-04-02`).

## Coordonnées StatsBomb
- **Référentiel** : coordonnées normalisées par équipe. Pour chaque événement, `x = 0` est le but de l'équipe qui fait l'action, `x = 120` est le but adverse. **Pas d'inversion à faire entre 1re et 2e mi-temps.**
- **Vérifié le 6 décembre 2026** sur le Clásico J31 (`match_id=267533`) : les `x` moyens des joueurs (Messi, Busquets, Modrić, Kroos) et du gardien sont stables entre les deux mi-temps.
- **Conséquence pour les indicateurs croisés** (PPDA, field tilt, etc.) : quand on utilise les événements de l'adversaire dans notre repère, il faut **inverser** les `x` : `x_nous = 120 - x_adversaire`.
- **Conséquence pour les indicateurs d'une seule équipe** : aucun ajustement, on utilise `x` tel quel.

## Normalisation des noms et colonnes optionnelles
- **Noms d'équipes** : normalisation **en mémoire** via `src/common/team_names.py::normalize_team_names` (`Marseille` → `Olympique de Marseille`, `Caen` → `Stade Malherbe Caen`), appliquée à chaque fichier d'événements avant tout regroupement par équipe : 20 équipes par ligue, 80 au total. Les fichiers de `data/raw/` ne sont **jamais modifiés**.
- **Colonnes optionnelles** : l'audit 1.1 a trouvé 41 colonnes StatsBomb qui diffèrent d'un match ou d'une ligue à l'autre. Tout code qui lit les événements teste la présence des colonnes (`if col in df.columns`) avant de les utiliser (cartons, `ball_receipt_outcome`, `shot_type`, `dribble_outcome`, etc.).

## Tables de tirs (étape 1.3)
- **Trois fichiers** : `shots.parquet` (37 488 tirs hors penaltys, 31 colonnes, **uniquement des variables connues avant le tir**), `shots_reference.parquet` (même `shot_id`, colonnes pendant / après le tir) et `penalties.parquet` (400 penaltys, traités à part).
- **Colonnes exclues du modèle de xG** (présentes seulement dans `shots_reference.parquet`, jamais en entrée) : `shot_outcome`, `shot_end_location`, `ref_statsbomb_xg` (= `shot_statsbomb_xg` de StatsBomb), `shot_deflected`, `shot_saved_off_target`, `shot_saved_to_post`, `shot_redirect`, `shot_aerial_won`, `shot_one_on_one`, `shot_open_goal`, `shot_freeze_frame`. Un test (`tests/test_shots_table.py`) vérifie l'absence des colonnes interdites dans `shots.parquet`.
- **Bornage géométrique** : `distance_to_goal` et `shot_angle` sont calculés avec les coordonnées bornées à [0, 120] × [0, 80] ; les colonnes `x` et `y` restent brutes. Cas connu : un tir hors des bornes dans le match 3754162 (`x` jusqu'à 120,2 sur l'ensemble de la table).
- **Répartition** : 28 008 tirs train, 9 451 test, 29 demo.

## Sensibilité des seuils (étape 1.5, `notebooks/06_sensibilite_seuils.ipynb`)
- **Définitions testées** = celles de la production (recalcul identique ligne à ligne : 0 écart sur 2 268 lignes train) : `long_passes_pct` = part des passes de l'équipe de longueur **> seuil** ; `short_gk_passes_pct` = part de **toutes les passes du gardien** (pas seulement les `Goal Kick`) de longueur **< seuil**.
- **Résultats** : seuils 30 / 35 / 40 (passes longues) et 35 / 40 / 45 (gardien). Spearman sur les moyennes par équipe : 0,975 à 0,990 (passes longues), 0,985 à 0,995 (gardien) ; minimum par ligue 0,952 et 0,982. Déplacer le seuil de 5 unités décale le pourcentage de 4 à 6 points (passes longues) et de 3,6 à 3,8 points (gardien), pour toutes les équipes dans le même sens : le **niveau** change, le **classement** non. Toute valeur affichée doit citer son seuil.
- **Histogrammes** : aucune cassure naturelle à 35 pour l'ensemble des passes (35 est une convention) ; passes de gardien bimodales (modes vers 20 et 60) avec un creux large et plat de 35 à 45 qui contient 40.
- **Décision** : seuils **35** et **40** conservés (validés le 20 décembre 2026). Limite : test fait sur les matchs d'entraînement des 4 ligues 2015/16 seulement.

## `player_match_stats` (étape 1.6, `src/ingestion/build_player_match_stats.py`)
- **Contenu** : une ligne par joueur et par match (42 096 lignes, 1 517 matchs, tous les splits ; colonne `split`), 22 colonnes ; `ref_statsbomb_xg_sum` est une colonne de **référence**.
- **Titulaires** : événements `Starting XI` uniquement (pas `Tactical Shift`). Identifiants convertis en entiers. Un remplaçant entre à l'événement `Substitution` (`substitution_replacement_id`) ; le joueur sorti est `player_id` de l'événement.
- **Réceptions** : seulement les réceptions réussies (`ball_receipt_outcome` différent de `Incomplete` ; NaN = réussie).
- **`quick_losses`** : perte de balle du même joueur dans la **même période**, avec `0 <= t_perte - t_réception < 5` secondes (`t = minute * 60 + second`), la réception étant la dernière réception réussie du joueur.
- **Cartons** : `Second Yellow` et `Red Card` dans `foul_committed_card` et `bad_behaviour_card` (colonnes gérées si présentes). Une expulsion ne compte que si le joueur est réellement en jeu (entré, `t_carton >= entrée`, pas encore remplacé) ; `sortie = min(remplacement, expulsion, fin de match)`. Sur 413 expulsions, 408 sont prises en compte ; 5 sont ignorées (4 cartons à un joueur resté sur le banc, 1 carton après un remplacement).
- **Durée** : jamais la dernière ligne du fichier (l'ordre des lignes n'est pas chronologique). Horloge continue : `duree_p1 = max(2700, dernière seconde de la période 1)` et la période 2 est décalée de `duree_p1 - 2700`. La fin du match est la plus grande seconde de la période 2.
- **Contrôles** : 20 équipes par ligue (80 au total) ; 11 à 14 joueurs par équipe et par match (aucune exception) ; invariant `somme(minutes_played) = 11 × durée − somme(durée − t_expulsion)` vérifié sur les 3 034 équipes-matchs (écart nul, tolérance 1e-6 minute) ; tirs et xG de référence identiques à `shots.parquet` / `shots_reference.parquet` (37 488 tirs, écart xG < 1e-6) ; `% progression par demi-espaces` recalculé depuis les joueurs identique à l'indicateur #11.
- **Limites documentées** (en-tête du script) : sorties temporaires `Player Off` / `Player On` ignorées (1 505 / 1 489 événements, 16 `Player Off` sans retour, médiane 40 s, maximum 712 s) ; résolution d'une seconde ; un carton dans la même seconde qu'un remplacement est traité comme un remplacement ; pas de prolongations dans les données.
- **À confirmer en groupe** : lecture de `quick_losses` (« perte rapide après réception réussie »), qui sert à la formulation « neutralisation probable » de la bible (chapitre 8.5).

## Contrat JSON (étape 1.8, `src/common/schema.py`, `docs/contrat_json.md`)
- Version 1.0, modèles pydantic v2 (`extra="forbid"`, NaN et infinis refusés), fixture `tests/fixtures/rapport_exemple.json` (match de démo, marqué FIXTURE) et tests `tests/test_schema.py`.
- `rang_ligue` accepte `null` quand `valeur` est `null`. Les « nombres décrits dans meta » acceptés dans le texte de l'agent sont les comptes et seuils du rapport lui-même (interprétation validée). Décimales d'affichage par défaut : `z` et `ecart` 1, `distance` 2, `part_progression` 0.

## Données externes et xG
- **Source unique** : StatsBomb Open Data (aucune autre donnée externe). Toute publication cite StatsBomb.
- `xg_sb_*` (indicateurs #12 à #14) et `ref_statsbomb_xg` sont des valeurs **StatsBomb provisoires, réservées à la comparaison** ; elles seront relues avec le xG maison (Partie 2). `xg_sb_generated` et `xg_sb_conceded` sont des images miroir l'une de l'autre dans la table d'indicateurs.

## Cibles de prévision (étape 1.7, `notebooks/07_choix_cibles.ipynb`) — **À confirmer en groupe avant le 27 décembre**
- **Aucune liste n'est figée.** Le notebook propose trois listes de 6 à 8 cibles (A « signal d'abord », B « liste de la bible », C « adversaire et lieu ») avec leur justification et leurs limites.
- **Décisions déjà prises** : `counter_attack_shots_pct` est **écarté des cibles** (le hasard d'échantillonnage explique environ 89 % de sa variation d'un match à l'autre ; sa place est dans le profil). `pressures_per_min` **n'est pas figé comme cible** tant que les 5 matchs aux valeurs les plus basses n'ont pas été audités avec R2 (60 à 82 pressions contre un 5e centile de 91 à 92 ; somme des minutes de possession supérieure à la durée de jeu de 2 à 14 minutes).
- **Constats utilisés** : signal net sur `long_passes_pct`, `short_gk_passes_pct`, `half_space_receptions_pct`, `field_tilt_pct` ; le PPDA dépend surtout de l'adversaire (28 % de variance contre 6,5 % pour l'équipe) ; effet domicile d'environ 0,6 écart-type sur `field_tilt_pct`, `loss_height`, `recovery_height`.
- **Référence à battre** (bible, 8.2) : la moyenne de l'équipe sur la saison jusque-là ; en pratique une moyenne glissante sur 5 matchs fait en général moins bien.

## Gel du socle de données (étape 1.9)
- Tables attendues dans `data/processed/` : 1 517 matchs (`all_matches`, `match_splits`), 37 488 tirs, 400 penaltys, 3 034 lignes d'indicateurs (4 ligues), 42 096 lignes `player_match_stats`. Dictionnaire : `docs/dictionnaire_donnees.md` (généré, `python -m src.common.make_dictionary`).
- **Tag `v0.1-data`** : à poser sur le commit de l'étape 1.9. **À confirmer en groupe** : le tag est-il publié sur GitHub ou gardé local ? (la consigne initiale était local seulement).

## xG maison (Partie 2, branche `feat/p2-xg`)
- **Matrice de variables (étape 2.1, `src/models/xg_features.py`)** : 22 variables connues avant le tir (6 numériques, 8 booléennes, 8 catégorielles) ; 0 colonne de `shots_reference.parquet` ni identifiant ; imputation neutre `0.0` sur `kp_length` / `kp_angle` manquants (`7 833` tirs sur `train`) en conservant `has_key_pass` ; regroupement `"Other"` (`< 50` tirs) ajusté strictement dans chaque pli ; `X_train` encodé = `28 008 × 58` (`0` NaN). Validation croisée groupée `GroupKFold(n_splits=5)` par `match_id`, seed `42` (taux de buts par pli : `8,73 %` à `9,71 %`).
- **Baseline de référence (étape 2.2, `src/models/xg_baseline.py`)** : taux de buts lissé par zone géométrique (`distance_to_goal` × `shot_angle`), 8 tranches de distance × 3 d'angle avec fusions géométriques déterministes (17 zones, effectif min `109` tirs sur `train`, aucune zone sous `100` tirs).
  - Grille de lissage `m` : `(0, 5, 10, 20, 50, 100, 200)` ; sélection imbriquée strictement sur les 4 plis d'entraînement (`m` retenu par pli externe : `[20, 20, 20, 10, 10]`).
  - Scores OOF (`28 008` tirs `train`) : **log-loss = `0,274779`**, **Brier = `0,077472`** (vs constante OOF : log-loss = `0,310781`, Brier = `0,084829` ; gain : `-0,036003` log-loss / `-0,007358` Brier).
  - Calibration OOF en 5 quantiles : écart absolu maximal `0,0031`.
  - Prédictions OOF sauvegardées dans `data/processed/xg/oof_baseline.parquet` (ignoré par git via `*.parquet`).
- **Régression logistique L2 (étape 2.3, `src/models/xg_logreg.py`)** : `FeatureUnion` réutilisant `make_preprocessor(scale_numeric=True)` + 3 transformations déterministes (`log1p(distance_to_goal)`, `distance_to_goal²`, `|y - 40|`) ; sans `class_weight` ; `C ∈ (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)` sélectionné par CV groupée imbriquée (`C` retenu par pli externe : `[10.0, 3.0, 3.0, 3.0, 3.0]`).
  - Scores OOF (`28 008` tirs `train`) : **log-loss = `0,255718`**, **Brier = `0,072035`** (vs baseline : `-0,019060` log-loss, IC 95 % bootstrap par match `[-0,021585, -0,016487]` ; `-0,005437` Brier, IC 95 % `[-0,006199, -0,004618]` ; amélioration sur les 5 plis).
  - Calibration OOF : somme xG = **`2 623,85`** vs **`2 621`** buts observés (`+2,85`) ; écart max en 5 quantiles = `0,0051`.
  - Colinéarités signalées (non corrigées en silence) : `distance_to_goal` (`-2,6302`) vs `distance_to_goal²` (`+0,9135`) et `log1p_distance_to_goal` (`+0,8066`) ; `has_key_pass` (`-0,4871`) vs modalités `"none"` des colonnes `kp_*` ; `kp_through_ball` et `kp_technique_Through Ball` identiques (`+0,5693`).
  - Prédictions OOF sauvegardées dans `data/processed/xg/oof_logreg.parquet`.
- **LightGBM (étape 2.4, `src/models/xg_gbm.py`)** : mêmes variables (`make_preprocessor(scale_numeric=False)` ajusté strictement dans chaque pli) et mêmes 5 plis CV ; recherche aléatoire de 40 configurations (seed `42`) avec arrêt anticipé (`early_stopping_rounds=50`) sur un sous-ensemble interne groupé par `match_id` (`GroupShuffleSplit`, 15 %, disjoint du pli de validation externe).
  - Meilleure configuration (`config_id=17`) : `num_leaves=6`, `learning_rate=0,0778`, `min_child_samples=72`, `subsample=0,7848`, `colsample_bytree=0,6645`, `reg_lambda=5,0104`.
  - Test des contraintes de monotonie (`distance_to_goal`: `-1`, `shot_angle`: `+1`) : sans contrainte `log-loss = 0,255111` / `Brier = 0,072038` ; **avec contraintes monotones** `log-loss = 0,254993` / `Brier = 0,071958` (`-0,000118` log-loss).
  - Calibration OOF : somme xG = **`2 621,20`** vs **`2 621`** buts observés (`+0,20`) ; écart max en 5 quantiles = `0,0022`.
  - Comparaison OOF appariée (IC 95 % bootstrap par match, 1 000 rééchantillonnages, seed `42`) :
    - `gbm - baseline` : log-loss **`-0,019786`** (`[-0,022212, -0,017472]`), Brier **`-0,005514`** (`[-0,006280, -0,004782]`) — significatif.
    - `gbm - logreg` : log-loss **`-0,000726`** (**`[-0,001818, +0,000451]`**), Brier **`-0,000077`** (**`[-0,000375, +0,000210]`**) — **les deux IC 95 % incluent `0`**.
  - Prédictions OOF sauvegardées dans `data/processed/xg/oof_gbm.parquet`.
  - **Recommandation (règle de la bible) — À confirmer en groupe** : LightGBM ne bat pas la régression logistique de manière statistiquement claire sur `train` (les IC 95 % de `gbm - logreg` contiennent `0` pour log-loss et Brier). Selon la règle de la bible, la **régression logistique** est recommandée par simplicité et interprétabilité (le choix final reste à confirmer en groupe après l'évaluation finale de l'étape 2.5).
  - **Note de clôture (2027-01-01)** : choix tranché et validé en faveur de **`logreg`** avant l'exécution unique de l'étape 2.5 sur `test`.
- **Décision finale et évaluation unique sur `test` (étape 2.5, `xg_train.py`, `xg_evaluate.py`, `notebooks/08_xg_evaluation.ipynb`)** :
  - **Décision actée avant lecture de `test`** : modèle retenu = **régression logistique L2 (`logreg`)**, réentraînée sur tout `train` (`28 008` tirs, `C = 1,0` ; baseline zone `m = 10` ; constante `0,093580`).
  - **Scores sur `test` (`9 451` tirs, `382` matchs, `945` buts, taux de buts `10,00 %` vs `9,36 %` en `train`)** :
    - `constant` : log-loss = `0,325297` | Brier = `0,090033` | AUC = `0,500000`
    - `baseline` : log-loss = `0,288626` | Brier = `0,083103` | AUC = `0,747117`
    - **`logreg` (retenu)** : **log-loss = `0,267317`** | **Brier = `0,076738`** | **AUC = `0,797755`**
    - `statsbomb_ref` (externe) : log-loss = `0,256605` | Brier = `0,073155` | AUC = `0,817731`
  - **IC 95 % bootstrap par match (2 000 tirages, seed `42`)** :
    - `logreg - constant` : log-loss **`-0,057980`** (`[-0,064902, -0,050968]`), Brier **`-0,013295`** (`[-0,015353, -0,011139]`).
    - `logreg - baseline` : log-loss **`-0,021309`** (`[-0,025755, -0,017039]`), Brier **`-0,006365`** (`[-0,007805, -0,005049]`).
    - `logreg - statsbomb_ref` : log-loss **`+0,010711`** (`[+0,006626, +0,014751]`), Brier **`+0,003582`** (`[+0,002399, +0,004766]`).
  - **Sommes xG sur `test`** : `logreg = 898,21` (`-46,79` vs `945` buts), `statsbomb_ref = 888,60` (`-56,40` vs `945` buts). Détail par ligue (`logreg` vs buts) : Premier League `234,67 / 244`, Ligue 1 `194,25 / 224`, La Liga `239,74 / 247`, Serie A `229,54 / 230`.
  - **Comparaison équipe-match (`764` lignes) vs StatsBomb** : Pearson **`0,9307`**, Spearman **`0,9315`**, MAE **`0,1907`**.
  - **Limites actées (aucun réajustement après test)** : absence de `shot_freeze_frame` (position gardien/défenseurs), hausse du taux de buts `train` (`9,36 %`) → `test` (`10,00 %`), colinéarités documentées à l'étape 2.3.
- **Explicabilité du modèle final `logreg` (étape 2.6, `src/models/xg_explain.py`, `notebooks/09_xg_shap.ipynb`)** : réalisée strictement sur `split == "train"` (`28 008` tirs), sans réentraînement ni lecture de `test` / `shots_reference.parquet`.
  - **Vérifications numériques exactes** (`shap.LinearExplainer`, `maskers.Independent` sur les `28 008` tirs `train`) : `base_value = -2,779050` (log-odds), erreur max d'additivité **`7,105e-15`**, erreur max `sigmoid` vs `predict_proba` **`0,000e+00`**, erreur max de conservation SHAP regroupé **`5,329e-15`**.
  - **Top facteurs SHAP regroupés par concept football** (`mean(|SHAP|)` en log-odds, somme avant `abs`) : Distance au but (`0,7933`), Angle de tir (`0,4235`), Partie du corps (`0,3106`), Passe clé / profondeur (`0,1847`), Technique de frappe (`0,1655`), Séquence de jeu (`0,1079`), Type de tir (`0,0993`), Pression défensive (`0,0813`), Position latérale Y (`0,0439`), Première intention (`0,0223`), Après dribble (`0,0001`).
  - **Prudence d'interprétation (colinéarités signalées dans le tableau de coefficients)** : les 4 groupes marqués (`distance_to_goal / log1p / distance²`, `has_key_pass` vs modalités `"none"`, doublon `kp_through_ball / kp_technique_Through Ball`, et `shot_type_Other` = 5 tirs directs sur corner) ne doivent jamais être interprétés isolément via leur odds ratio individuel.
- **Notation de tous les tirs et branchement dans les indicateurs (étape 2.7, `src/models/xg_score_shots.py`, `src/indicators/attach_xg_model.py`, `compute_all_leagues.py`)** :
  - **Convention anti-fuite de `shots_scored.parquet`** (`37 488` tirs hors pénaltys, non versionné) : `split == "train"` utilise strictement les prédictions hors-pli (`oof_logreg.parquet`, `xg_source = "oof_logreg"`) ; `split == "test"` et `split == "demo"` utilisent `model_logreg.joblib` (`xg_source = "model_logreg"`), avec égalité exacte vérifiée face à `preds_test.parquet` (`max_diff = 0,000e+00`).
  - **Traitement des pénaltys (conforme à `docs/indicateurs.md` v1.2 et `schema.py`)** : tous les indicateurs xG (`xg_generated`, `xg_per_shot`, `xg_conceded`) sont **strictement hors pénaltys**. Les `400` pénaltys restent séparés dans `penalties.parquet` (`300` buts, taux `75,00 %` : `train` `289 / 217` soit `75,09 %`, `test` `111 / 83` soit `74,77 %`, `demo` `0`).
  - **Volumes et sommes xG maison hors pénaltys** : total `37 488` tirs, `3 569` buts, **`3 524,37` xG** (`-44,63`).
    - Par split : `train` `28 008` tirs / `2 621` buts / **`2 623,85` xG** (`+2,85`), `test` `9 451` tirs / `945` buts / **`898,21` xG** (`-46,79`), `demo` `29` tirs / `3` buts / **`2,31` xG** (`-0,69`).
    - Par ligue : Premier League `9 817` / `914` / `963,64` (`+49,64`), Ligue 1 `8 723` / `852` / `789,84` (`-62,16`), La Liga `9 071` / `945` / `919,59` (`-25,41`), Serie A `9 877` / `858` / `851,30` (`-6,70`).
  - **Branchement dans `team_match_indicators_4ligues.parquet` (`3 034 × 28`)** : ajout de `xg_generated`, `xg_per_shot` (`1` `NaN` pour le match à `0` tir hors pénalty), `xg_conceded` en **conservant intégralement** `xg_sb_generated`, `xg_sb_per_shot`, `xg_sb_conceded` côte à côte. Conservation exacte vérifiée (`somme(xg_generated) = somme(xg_conceded) = 3 524,3691`).
- **Gel documentaire et propreté du dépôt (étape 2.8, checklist P2)** :
  - **Figé en V1 (M1)** : `logreg` (`C = 1.0`, 22 variables pré-tir, hors pénaltys), coupure temporelle `2016-03-07`, évaluation `test` unique (`metrics_test.json` verrouillé), `shots_scored.parquet` (`oof_logreg` pour `train`, `model_logreg` pour `test`/`demo`), `team_match_indicators_4ligues.parquet` (`3 034 × 28` avec `xg_sb_*` conservés), `data/processed/xg/` ignoré dans `.gitignore`, notebooks `08` et `09` exécutés.
  - **Reporté en V2 (hors périmètre P2)** : intégration de `shot_freeze_frame` (position gardien/défenseurs) ou de données de tracking (`pitchacker`), déduplication des colinéarités mineures documentées en 2.3 (non touchées après lecture du `test`), modélisation dédiée des pénaltys.
