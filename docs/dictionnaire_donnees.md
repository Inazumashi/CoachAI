# Dictionnaire de données — CoachAI

Fichier **généré automatiquement** par `python -m src.common.make_dictionary` à partir des fichiers `.parquet` de `data/processed/` (non versionnés : ils sont reconstruits par le pipeline décrit dans le `README.md`). Ne pas l'éditer à la main.

Les colonnes `Manquants` donnent le nombre et la part de valeurs nulles ; `Min / Max` vaut pour les colonnes numériques et les dates, la cardinalité pour les autres.

## Sommaire

- `all_matches`
- `matches_laliga_1516`
- `match_splits`
- `shots`
- `shots_reference`
- `penalties`
- `team_match_indicators`
- `team_match_indicators_4ligues`
- `shots_scored`
- `player_match_stats`

## `all_matches`

- **Chemin** : `data/processed/all_matches.parquet`
- **Lignes × colonnes** : 1 517 × 55
- **Clé primaire attendue** : `match_id` — unique
- **Rôle** : Calendrier et métadonnées des 1 517 matchs des 4 ligues (étape 1.1 / téléchargement).

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `match_id` | int64 | 0 (0.0 %) | 265839 / 3901263 | 3754078 |
| `match_date` | str | 0 (0.0 %) | 171 valeurs distinctes | 2015-08-08 |
| `kick_off` | str | 0 (0.0 %) | 40 valeurs distinctes | 18:30:00.000 |
| `home_score` | int64 | 0 (0.0 %) | 0 / 10 | 2 |
| `away_score` | int64 | 0 (0.0 %) | 0 / 9 | 2 |
| `match_status` | str | 0 (0.0 %) | 1 valeurs distinctes | available |
| `match_status_360` | str | 0 (0.0 %) | 3 valeurs distinctes | scheduled |
| `last_updated` | str | 0 (0.0 %) | 1 483 valeurs distinctes | 2022-07-08T20:50:15.565471 |
| `last_updated_360` | string | 1 104 (72.8 %) | 2 valeurs distinctes | 2021-06-13T16:17:31.694 |
| `match_week` | int64 | 0 (0.0 %) | 1 / 38 | 1 |
| `competition_id` | int64 | 0 (0.0 %) | 2 / 12 | 2 |
| `competition_country_name` | str | 0 (0.0 %) | 4 valeurs distinctes | England |
| `competition_name` | str | 0 (0.0 %) | 4 valeurs distinctes | Premier League |
| `competition` | str | 0 (0.0 %) | 4 valeurs distinctes | England - Premier League |
| `season_id` | int64 | 0 (0.0 %) | 27 / 27 | 27 |
| `season` | str | 0 (0.0 %) | 1 valeurs distinctes | 2015/2016 |
| `home_team_id` | int64 | 0 (0.0 %) | 1 / 2736 | 33 |
| `home_team` | str | 0 (0.0 %) | 80 valeurs distinctes | Chelsea |
| `home_team_gender` | str | 0 (0.0 %) | 1 valeurs distinctes | male |
| `home_team_group` | string | 1 517 (100.0 %) | — | — |
| `home_team_country_id` | int64 | 0 (0.0 %) | 68 / 249 | 68 |
| `home_team_country_name` | str | 0 (0.0 %) | 6 valeurs distinctes | England |
| `away_team_id` | int64 | 0 (0.0 %) | 1 / 2736 | 26 |
| `away_team` | str | 0 (0.0 %) | 80 valeurs distinctes | Swansea City |
| `away_team_gender` | str | 0 (0.0 %) | 1 valeurs distinctes | male |
| `away_team_group` | string | 1 517 (100.0 %) | — | — |
| `away_team_country_id` | int64 | 0 (0.0 %) | 68 / 249 | 249 |
| `away_team_country_name` | str | 0 (0.0 %) | 6 valeurs distinctes | Wales |
| `competition_stage_id` | int64 | 0 (0.0 %) | 1 / 1 | 1 |
| `competition_stage` | str | 0 (0.0 %) | 1 valeurs distinctes | Regular Season |
| `stadium_id` | float64 | 5 (0.3 %) | 2 / 1.00132e+06 | 10 |
| `stadium` | str | 5 (0.3 %) | 77 valeurs distinctes | Stamford Bridge |
| `stadium_country_id` | float64 | 5 (0.3 %) | 68 / 249 | 68 |
| `stadium_country_name` | str | 5 (0.3 %) | 6 valeurs distinctes | England |
| `referee_id` | float64 | 49 (3.2 %) | 1 / 1.00825e+06 | 1 |
| `referee` | str | 49 (3.2 %) | 96 valeurs distinctes | Michael Oliver |
| `referee_country_id` | float64 | 49 (3.2 %) | 68 / 214 | 68 |
| `referee_country_name` | str | 49 (3.2 %) | 4 valeurs distinctes | England |
| `home_managers` | str | 0 (0.0 %) | 131 valeurs distinctes | José Mario Felix dos Santos Mourinho |
| `away_managers` | str | 0 (0.0 %) | 126 valeurs distinctes | Garry Monk |
| `home_manager_id` | string | 30 (2.0 %) | 130 valeurs distinctes | 383 |
| `home_manager_name` | str | 30 (2.0 %) | 130 valeurs distinctes | José Mario Felix dos Santos Mourinho |
| `home_manager_nickname` | str | 1 033 (68.1 %) | 37 valeurs distinctes | José Mourinho |
| `home_manager_dob` | str | 31 (2.0 %) | 128 valeurs distinctes | 1963-01-26 |
| `home_manager_country_id` | string | 30 (2.0 %) | 27 valeurs distinctes | 183 |
| `home_manager_country_name` | str | 30 (2.0 %) | 23 valeurs distinctes | Portugal |
| `away_manager_id` | string | 28 (1.8 %) | 125 valeurs distinctes | 270 |
| `away_manager_name` | str | 28 (1.8 %) | 125 valeurs distinctes | Garry Monk |
| `away_manager_nickname` | str | 1 034 (68.2 %) | 35 valeurs distinctes | Mauricio Pochettino |
| `away_manager_dob` | str | 28 (1.8 %) | 124 valeurs distinctes | 1979-03-06 |
| `away_manager_country_id` | string | 28 (1.8 %) | 23 valeurs distinctes | 68 |
| `away_manager_country_name` | str | 28 (1.8 %) | 20 valeurs distinctes | England |
| `data_version` | str | 2 (0.1 %) | 1 valeurs distinctes | 1.1.0 |
| `shot_fidelity_version` | str | 2 (0.1 %) | 1 valeurs distinctes | 2 |
| `xy_fidelity_version` | str | 2 (0.1 %) | 1 valeurs distinctes | 2 |

## `matches_laliga_1516`

- **Chemin** : `data/processed/matches_laliga_1516.parquet`
- **Lignes × colonnes** : 380 × 55
- **Clé primaire attendue** : `match_id` — unique
- **Rôle** : Sous-ensemble La Liga 2015/16 (380 matchs) ; référence de départ du pipeline.

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `match_id` | int64 | 0 (0.0 %) | 265839 / 3825908 | 3825562 |
| `match_date` | str | 0 (0.0 %) | 120 valeurs distinctes | 2015-08-21 |
| `kick_off` | str | 0 (0.0 %) | 21 valeurs distinctes | 20:30:00.000 |
| `home_score` | int64 | 0 (0.0 %) | 0 / 10 | 0 |
| `away_score` | int64 | 0 (0.0 %) | 0 / 8 | 0 |
| `match_status` | str | 0 (0.0 %) | 1 valeurs distinctes | available |
| `match_status_360` | str | 0 (0.0 %) | 2 valeurs distinctes | unscheduled |
| `last_updated` | str | 0 (0.0 %) | 377 valeurs distinctes | 2022-02-14T13:21:45.007898 |
| `last_updated_360` | str | 347 (91.3 %) | 1 valeurs distinctes | 2021-06-13T16:17:31.694 |
| `match_week` | int64 | 0 (0.0 %) | 1 / 38 | 1 |
| `competition_id` | int64 | 0 (0.0 %) | 11 / 11 | 11 |
| `competition_country_name` | str | 0 (0.0 %) | 1 valeurs distinctes | Spain |
| `competition_name` | str | 0 (0.0 %) | 1 valeurs distinctes | La Liga |
| `competition` | str | 0 (0.0 %) | 1 valeurs distinctes | Spain - La Liga |
| `season_id` | int64 | 0 (0.0 %) | 27 / 27 | 27 |
| `season` | str | 0 (0.0 %) | 1 valeurs distinctes | 2015/2016 |
| `home_team_id` | int64 | 0 (0.0 %) | 207 / 1049 | 223 |
| `home_team` | str | 0 (0.0 %) | 20 valeurs distinctes | Málaga |
| `home_team_gender` | str | 0 (0.0 %) | 1 valeurs distinctes | male |
| `home_team_group` | string | 380 (100.0 %) | — | — |
| `home_team_country_id` | int64 | 0 (0.0 %) | 214 / 214 | 214 |
| `home_team_country_name` | str | 0 (0.0 %) | 1 valeurs distinctes | Spain |
| `away_team_id` | int64 | 0 (0.0 %) | 207 / 1049 | 213 |
| `away_team` | str | 0 (0.0 %) | 20 valeurs distinctes | Sevilla |
| `away_team_gender` | str | 0 (0.0 %) | 1 valeurs distinctes | male |
| `away_team_group` | string | 380 (100.0 %) | — | — |
| `away_team_country_id` | int64 | 0 (0.0 %) | 214 / 214 | 214 |
| `away_team_country_name` | str | 0 (0.0 %) | 1 valeurs distinctes | Spain |
| `competition_stage_id` | int64 | 0 (0.0 %) | 1 / 1 | 1 |
| `competition_stage` | str | 0 (0.0 %) | 1 valeurs distinctes | Regular Season |
| `stadium_id` | int64 | 0 (0.0 %) | 342 / 5043 | 346 |
| `stadium` | str | 0 (0.0 %) | 20 valeurs distinctes | Estadio La Rosaleda |
| `stadium_country_id` | int64 | 0 (0.0 %) | 214 / 214 | 214 |
| `stadium_country_name` | str | 0 (0.0 %) | 1 valeurs distinctes | Spain |
| `referee_id` | float64 | 19 (5.0 %) | 180 / 2728 | 212 |
| `referee` | str | 19 (5.0 %) | 20 valeurs distinctes | Alfonso Álvarez Izquierdo |
| `referee_country_id` | float64 | 19 (5.0 %) | 214 / 214 | 214 |
| `referee_country_name` | str | 19 (5.0 %) | 1 valeurs distinctes | Spain |
| `home_managers` | str | 0 (0.0 %) | 36 valeurs distinctes | Javier Gracia Carlos |
| `away_managers` | str | 0 (0.0 %) | 32 valeurs distinctes | Unai Emery Etxegoien |
| `home_manager_id` | string | 3 (0.8 %) | 35 valeurs distinctes | 188 |
| `home_manager_name` | str | 3 (0.8 %) | 35 valeurs distinctes | Javier Gracia Carlos |
| `home_manager_nickname` | str | 40 (10.5 %) | 27 valeurs distinctes | Javi Gracia |
| `home_manager_dob` | str | 3 (0.8 %) | 35 valeurs distinctes | 1970-05-01 |
| `home_manager_country_id` | string | 3 (0.8 %) | 11 valeurs distinctes | 214 |
| `home_manager_country_name` | str | 3 (0.8 %) | 11 valeurs distinctes | Spain |
| `away_manager_id` | string | 0 (0.0 %) | 32 valeurs distinctes | 21 |
| `away_manager_name` | str | 0 (0.0 %) | 32 valeurs distinctes | Unai Emery Etxegoien |
| `away_manager_nickname` | str | 38 (10.0 %) | 26 valeurs distinctes | Unai Emery |
| `away_manager_dob` | str | 0 (0.0 %) | 32 valeurs distinctes | 1971-11-03 |
| `away_manager_country_id` | string | 0 (0.0 %) | 9 valeurs distinctes | 214 |
| `away_manager_country_name` | str | 0 (0.0 %) | 9 valeurs distinctes | Spain |
| `data_version` | str | 0 (0.0 %) | 1 valeurs distinctes | 1.1.0 |
| `shot_fidelity_version` | str | 0 (0.0 %) | 1 valeurs distinctes | 2 |
| `xy_fidelity_version` | str | 0 (0.0 %) | 1 valeurs distinctes | 2 |

## `match_splits`

- **Chemin** : `data/processed/match_splits.parquet`
- **Lignes × colonnes** : 1 517 × 5
- **Clé primaire attendue** : `match_id` — unique
- **Rôle** : Découpage anti-fuite train / test / demo (étape 1.2), coupure au 2016-03-07.

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `match_id` | int64 | 0 (0.0 %) | 265839 / 3901263 | 3754078 |
| `competition_id` | int64 | 0 (0.0 %) | 2 / 12 | 2 |
| `match_date` | str | 0 (0.0 %) | 171 valeurs distinctes | 2015-08-08 |
| `match_week` | int64 | 0 (0.0 %) | 1 / 38 | 1 |
| `split` | str | 0 (0.0 %) | 3 valeurs distinctes | train |

## `shots`

- **Chemin** : `data/processed/shots.parquet`
- **Lignes × colonnes** : 37 488 × 31
- **Clé primaire attendue** : `shot_id` — unique
- **Rôle** : Tirs hors penaltys avec UNIQUEMENT des variables connues avant le tir : entrée du xG maison (étape 1.3).

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `shot_id` | str | 0 (0.0 %) | 37 488 valeurs distinctes | 018abfd4-ee98-402b-85d8-97a49c43b08e |
| `match_id` | int64 | 0 (0.0 %) | 265839 / 3901263 | 3754078 |
| `competition_id` | int64 | 0 (0.0 %) | 2 / 12 | 2 |
| `match_date` | str | 0 (0.0 %) | 171 valeurs distinctes | 2015-08-08 |
| `team` | str | 0 (0.0 %) | 80 valeurs distinctes | Swansea City |
| `opponent` | str | 0 (0.0 %) | 80 valeurs distinctes | Chelsea |
| `player` | str | 0 (0.0 %) | 1 806 valeurs distinctes | Bafétimbi Gomis |
| `split` | str | 0 (0.0 %) | 3 valeurs distinctes | train |
| `is_goal` | int64 | 0 (0.0 %) | 0 / 1 | 0 |
| `x` | float64 | 0 (0.0 %) | 35.4 / 120.2 | 114.7 |
| `y` | float64 | 0 (0.0 %) | 0.3 / 79.6 | 31.9 |
| `distance_to_goal` | float64 | 0 (0.0 %) | 0.632456 / 88.8332 | 9.67988 |
| `shot_angle` | float64 | 0 (0.0 %) | 0 / 3.14159 | 0.499527 |
| `shot_body_part` | str | 0 (0.0 %) | 4 valeurs distinctes | Head |
| `shot_technique` | str | 0 (0.0 %) | 7 valeurs distinctes | Normal |
| `shot_type` | str | 0 (0.0 %) | 3 valeurs distinctes | Open Play |
| `play_pattern` | str | 0 (0.0 %) | 9 valeurs distinctes | From Corner |
| `shot_first_time` | bool | 0 (0.0 %) | 2 valeurs (bool) | False |
| `under_pressure` | bool | 0 (0.0 %) | 2 valeurs (bool) | True |
| `shot_follows_dribble` | bool | 0 (0.0 %) | 2 valeurs (bool) | False |
| `has_key_pass` | bool | 0 (0.0 %) | 2 valeurs (bool) | True |
| `kp_length` | float64 | 10 453 (27.9 %) | 0 / 102.225 | 36.7935 |
| `kp_angle` | float64 | 10 453 (27.9 %) | -3.12218 / 3.14159 | 1.77885 |
| `kp_height` | str | 0 (0.0 %) | 4 valeurs distinctes | High Pass |
| `kp_cross` | bool | 0 (0.0 %) | 2 valeurs (bool) | False |
| `kp_cut_back` | bool | 0 (0.0 %) | 2 valeurs (bool) | False |
| `kp_through_ball` | bool | 0 (0.0 %) | 2 valeurs (bool) | False |
| `kp_switch` | bool | 0 (0.0 %) | 2 valeurs (bool) | False |
| `kp_technique` | str | 0 (0.0 %) | 5 valeurs distinctes | Inswinging |
| `kp_type` | str | 0 (0.0 %) | 8 valeurs distinctes | Corner |
| `kp_body_part` | str | 0 (0.0 %) | 8 valeurs distinctes | Right Foot |

## `shots_reference`

- **Chemin** : `data/processed/shots_reference.parquet`
- **Lignes × colonnes** : 37 488 × 12
- **Clé primaire attendue** : `shot_id` — unique
- **Rôle** : Colonnes pendant / après le tir (dont `ref_statsbomb_xg`) : référence de comparaison, jamais une entrée de modèle (étape 1.3).

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `shot_id` | str | 0 (0.0 %) | 37 488 valeurs distinctes | 018abfd4-ee98-402b-85d8-97a49c43b08e |
| `shot_outcome` | str | 0 (0.0 %) | 8 valeurs distinctes | Off T |
| `shot_end_location` | object | 0 (0.0 %) | n/a (valeurs imbriquées) | [120.0, 46.2, 0.8] |
| `ref_statsbomb_xg` | float64 | 0 (0.0 %) | 0.00018 / 0.995122 | 0.0716005 |
| `shot_deflected` | object | 36 971 (98.6 %) | 1 valeurs distinctes | True |
| `shot_saved_off_target` | object | 37 343 (99.6 %) | 1 valeurs distinctes | True |
| `shot_saved_to_post` | object | 37 372 (99.7 %) | 1 valeurs distinctes | True |
| `shot_redirect` | object | 37 409 (99.8 %) | 1 valeurs distinctes | True |
| `shot_aerial_won` | object | 34 131 (91.0 %) | 1 valeurs distinctes | True |
| `shot_one_on_one` | object | 35 631 (95.0 %) | 1 valeurs distinctes | True |
| `shot_open_goal` | object | 37 100 (99.0 %) | 1 valeurs distinctes | True |
| `shot_freeze_frame` | object | 0 (0.0 %) | n/a (valeurs imbriquées) | [{'location': array([112.3, 40. ]), 'player': {'id': 3347, … |

## `penalties`

- **Chemin** : `data/processed/penalties.parquet`
- **Lignes × colonnes** : 400 × 9
- **Clé primaire attendue** : `shot_id` — unique
- **Rôle** : Penaltys traités à part (identifiants, split, `is_goal`) (étape 1.3).

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `shot_id` | str | 0 (0.0 %) | 400 valeurs distinctes | c6449f88-065a-4ed9-a5a3-5b66eea49733 |
| `match_id` | int64 | 0 (0.0 %) | 265944 / 3901262 | 3754078 |
| `competition_id` | int64 | 0 (0.0 %) | 2 / 12 | 2 |
| `match_date` | str | 0 (0.0 %) | 108 valeurs distinctes | 2015-08-08 |
| `team` | str | 0 (0.0 %) | 79 valeurs distinctes | Swansea City |
| `opponent` | str | 0 (0.0 %) | 80 valeurs distinctes | Chelsea |
| `player` | str | 0 (0.0 %) | 194 valeurs distinctes | Bafétimbi Gomis |
| `split` | str | 0 (0.0 %) | 2 valeurs distinctes | train |
| `is_goal` | int64 | 0 (0.0 %) | 0 / 1 | 1 |

## `team_match_indicators`

- **Chemin** : `data/processed/team_match_indicators.parquet`
- **Lignes × colonnes** : 760 × 22
- **Clé primaire attendue** : `match_id, team` — unique
- **Rôle** : 15 indicateurs par équipe et par match, La Liga seulement (étape 17, version de référence).

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `match_id` | int64 | 0 (0.0 %) | 265839 / 3825908 | 3825562 |
| `match_date` | str | 0 (0.0 %) | 120 valeurs distinctes | 2015-08-21 |
| `match_week` | int64 | 0 (0.0 %) | 1 / 38 | 1 |
| `team` | str | 0 (0.0 %) | 20 valeurs distinctes | Málaga |
| `opponent` | str | 0 (0.0 %) | 20 valeurs distinctes | Sevilla |
| `is_home` | bool | 0 (0.0 %) | 2 valeurs (bool) | True |
| `goals_non_penalty` | int64 | 0 (0.0 %) | 0 / 9 | 0 |
| `ppda` | float64 | 0 (0.0 %) | 3.58696 / 26.8235 | 5.17391 |
| `counterpress_pct` | float64 | 0 (0.0 %) | 14.8148 / 55.8621 | 46.4567 |
| `pressures_per_min` | float64 | 0 (0.0 %) | 0.905991 / 10.8683 | 5.16854 |
| `recovery_height` | float64 | 0 (0.0 %) | 32.3659 / 71.271 | 53.7212 |
| `field_tilt_pct` | float64 | 0 (0.0 %) | 8.36013 / 91.6399 | 64.3979 |
| `loss_height` | float64 | 0 (0.0 %) | 43.3681 / 88.1109 | 65.9528 |
| `long_passes_pct` | float64 | 0 (0.0 %) | 6.61041 / 35.3135 | 15.9251 |
| `short_gk_passes_pct` | float64 | 0 (0.0 %) | 0 / 100 | 25 |
| `vertical_speed` | float64 | 0 (0.0 %) | 0.483358 / 2.65028 | 1.46344 |
| `half_space_receptions_pct` | float64 | 0 (0.0 %) | 18.2609 / 40.3571 | 32.6633 |
| `half_space_progression_pct` | float64 | 0 (0.0 %) | 0 / 55.8824 | 38.0952 |
| `xg_generated` | float64 | 0 (0.0 %) | 0 / 4.67588 | 1.08823 |
| `xg_per_shot` | float64 | 1 (0.1 %) | 0.0137402 / 0.359683 | 0.041855 |
| `xg_conceded` | float64 | 0 (0.0 %) | 0 / 4.67588 | 1.41468 |
| `counter_attack_shots_pct` | float64 | 1 (0.1 %) | 0 / 50 | 11.5385 |

## `team_match_indicators_4ligues`

- **Chemin** : `data/processed/team_match_indicators_4ligues.parquet`
- **Lignes × colonnes** : 3 034 × 28
- **Clé primaire attendue** : `match_id, team` — unique
- **Rôle** : 15 indicateurs par équipe et par match sur les 4 ligues : table des modèles P3 à P5 (étape 1.4, enrichie en étape 2.7 avec le xG maison `logreg` côte à côte avec la référence StatsBomb `xg_sb_*`).

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `match_id` | int64 | 0 (0.0 %) | 265839 / 3901263 | 3754078 |
| `competition_id` | int64 | 0 (0.0 %) | 2 / 12 | 2 |
| `league` | str | 0 (0.0 %) | 4 valeurs distinctes | England - Premier League |
| `match_date` | str | 0 (0.0 %) | 171 valeurs distinctes | 2015-08-08 |
| `match_week` | int64 | 0 (0.0 %) | 1 / 38 | 1 |
| `split` | str | 0 (0.0 %) | 3 valeurs distinctes | train |
| `team` | str | 0 (0.0 %) | 80 valeurs distinctes | Chelsea |
| `opponent` | str | 0 (0.0 %) | 80 valeurs distinctes | Swansea City |
| `is_home` | bool | 0 (0.0 %) | 2 valeurs (bool) | True |
| `goals_non_penalty` | int64 | 0 (0.0 %) | 0 / 9 | 1 |
| `ppda` | float64 | 0 (0.0 %) | 3.25 / 34.5625 | 9.11429 |
| `counterpress_pct` | float64 | 0 (0.0 %) | 14.8148 / 61.9048 | 36.9128 |
| `pressures_per_min` | float64 | 0 (0.0 %) | 0.826636 / 12.663 | 5.04263 |
| `recovery_height` | float64 | 0 (0.0 %) | 29.2604 / 71.271 | 50.5276 |
| `field_tilt_pct` | float64 | 0 (0.0 %) | 6.12245 / 93.8776 | 61.7021 |
| `loss_height` | float64 | 0 (0.0 %) | 43.3681 / 91.997 | 73.7497 |
| `long_passes_pct` | float64 | 0 (0.0 %) | 5.39112 / 35.3135 | 12.5 |
| `short_gk_passes_pct` | float64 | 0 (0.0 %) | 0 / 100 | 22.7273 |
| `vertical_speed` | float64 | 0 (0.0 %) | 0.418268 / 2.97206 | 0.62475 |
| `half_space_receptions_pct` | float64 | 0 (0.0 %) | 18.2609 / 40.3571 | 32.1101 |
| `half_space_progression_pct` | float64 | 0 (0.0 %) | 0 / 55.8824 | 31.8182 |
| `xg_sb_generated` | float64 | 0 (0.0 %) | 0 / 4.93971 | 0.486011 |
| `xg_sb_per_shot` | float64 | 1 (0.0 %) | 0.00719834 / 0.359683 | 0.0486011 |
| `xg_sb_conceded` | float64 | 0 (0.0 %) | 0 / 4.93971 | 1.68835 |
| `xg_generated` | float64 | 0 (0.0 %) | xG maison hors pénaltys (somme `shots_scored`) | 0.925 |
| `xg_per_shot` | float64 | 1 (0.03 %) | xG maison moyen / tir (`NaN` si 0 tir hors pénalty) | 0.066 |
| `xg_conceded` | float64 | 0 (0.0 %) | xG maison concédé (= `xg_generated` adverse) | 1.380 |
| `counter_attack_shots_pct` | float64 | 1 (0.0 %) | 0 / 100 | 10 |

## `shots_scored`

- **Chemin** : `data/processed/xg/shots_scored.parquet` (non versionné, ignoré par `.gitignore`)
- **Lignes × colonnes** : 37 488 × 11
- **Clé primaire attendue** : `shot_id` — unique
- **Rôle** : Tous les tirs hors pénaltys notés avec le modèle xG maison final (`logreg`, `C = 1.0`) sans fuite de données (étape 2.7).
- **Règles anti-fuite et séparation** :
  - Coupure temporelle unique au `2016-03-07` (`split == "train"` ≤ `2016-03-07`, `split == "test"` > `2016-03-07`, `split == "demo"` = Clásico `267533`).
  - `split == "train"` (`28 008` tirs) : prédictions strictement hors-pli depuis `oof_logreg.parquet` (`xg_source = "oof_logreg"`).
  - `split == "test"` (`9 451` tirs, évalué une seule fois) et `split == "demo"` (`29` tirs) : notés par `model_logreg.joblib` (`xg_source = "model_logreg"`).
  - Les `400` pénaltys restent strictement séparés dans `data/processed/penalties.parquet`.

| Colonne | Type | Rôle |
| :--- | :--- | :--- |
| `shot_id` | str | Identifiant unique du tir (`shots.parquet`) |
| `match_id` | int64 | Identifiant du match |
| `competition_id` | int64 | Identifiant de la ligue (`2`, `7`, `11`, `12`) |
| `match_date` | str | Date du match (`YYYY-MM-DD`) |
| `team` | str | Équipe tireuse (normalisée) |
| `opponent` | str | Équipe adverse (normalisée) |
| `player` | str | Joueur tireur |
| `split` | str | `train`, `test` ou `demo` |
| `is_goal` | int64 | Cible binaire (`1` si but hors pénalty, `0` sinon) |
| `xg` | float64 | Probabilité prédite strictement dans `(0, 1)` |
| `xg_source` | str | `oof_logreg` (`train`) ou `model_logreg` (`test`/`demo`) |

## `player_match_stats`

- **Chemin** : `data/processed/player_match_stats.parquet`
- **Lignes × colonnes** : 42 096 × 22
- **Clé primaire attendue** : `match_id, player_id` — unique
- **Rôle** : Statistiques par joueur et par match (dépendances P5, rôle des joueurs) (étape 1.6).

| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |
| :--- | :--- | ---: | :--- | :--- |
| `match_id` | int64 | 0 (0.0 %) | 265839 / 3901263 | 265839 |
| `competition_id` | int64 | 0 (0.0 %) | 2 / 12 | 11 |
| `match_date` | datetime64[us] | 0 (0.0 %) | 2015-08-07 / 2016-05-17 | 2016-02-28 00:00:00 |
| `split` | str | 0 (0.0 %) | 3 valeurs distinctes | train |
| `team` | str | 0 (0.0 %) | 80 valeurs distinctes | Barcelona |
| `player` | str | 0 (0.0 %) | 2 185 valeurs distinctes | Claudio Andrés Bravo Muñoz |
| `player_id` | int64 | 0 (0.0 %) | 2936 / 403392 | 4691 |
| `starter` | bool | 0 (0.0 %) | 2 valeurs (bool) | True |
| `minute_in` | float64 | 0 (0.0 %) | 0 / 102.05 | 0 |
| `minute_out` | float64 | 0 (0.0 %) | 0.516667 / 105.533 | 92.2333 |
| `minutes_played` | float64 | 0 (0.0 %) | 0.333333 / 105.533 | 92.2333 |
| `passes` | int64 | 0 (0.0 %) | 0 / 204 | 26 |
| `passes_completed` | int64 | 0 (0.0 %) | 0 / 186 | 22 |
| `progressive_passes` | int64 | 0 (0.0 %) | 0 / 22 | 4 |
| `progressive_passes_halfspace` | int64 | 0 (0.0 %) | 0 / 11 | 1 |
| `ball_receipts` | int64 | 0 (0.0 %) | 0 / 184 | 10 |
| `ball_receipts_halfspace` | int64 | 0 (0.0 %) | 0 / 80 | 5 |
| `pressures` | int64 | 0 (0.0 %) | 0 / 73 | 0 |
| `ball_losses` | int64 | 0 (0.0 %) | 0 / 46 | 4 |
| `quick_losses` | int64 | 0 (0.0 %) | 0 / 34 | 1 |
| `shots` | int64 | 0 (0.0 %) | 0 / 14 | 0 |
| `ref_statsbomb_xg_sum` | float64 | 0 (0.0 %) | 0 / 2.57852 | 0 |

## Documents de référence (`docs/`)

- `docs/indicateurs.md` : Spécification de référence des 15 indicateurs (version 1.2) : formules, seuils, journal des modifications.
- `docs/contrat_json.md` : Contrat JSON entre les modèles et l'agent (version 1.0) : champs, règles de validation, décimales d'affichage.
- `docs/dictionnaire_donnees.md` : Ce fichier, généré par `python -m src.common.make_dictionary`.
