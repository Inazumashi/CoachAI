# CoachAI

Outil d'aide à la décision tactique avant-match pour les staffs de football sans analyste, construit à partir des données d'événements StatsBomb Open Data.

## Installation

Prérequis : **Python 3.11 ou plus récent** (testé avec Python 3.12.2) et **Git**.

### 1. Récupérer le projet

```bash
git clone https://github.com/Inazumashi/coachai.git
cd coachai
```

### 2. Créer et activer l'environnement virtuel (`.venv`)

**Sous Windows (PowerShell) :**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> **Astuce Windows :** si `python` n'est pas reconnu, essaie `py -3.12 -m venv .venv` (ou le chemin complet vers `python.exe`). Si PowerShell bloque l'activation, exécute d'abord `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.

**Sous Mac / Linux (Terminal) :**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Une fois activé, `(.venv)` apparaît au début de la ligne de commande.

### 3. Installer les dépendances

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Ordre d'exécution du pipeline

Une fois l'environnement virtuel activé, exécute les scripts dans cet ordre depuis la racine du dépôt. Les fichiers de `data/raw/` et `data/processed/` ne sont jamais versionnés : ce pipeline les reconstruit.

```bash
# 1.0 Télécharger les matchs et les événements de La Liga 2015/2016 (380 matchs)
python -m src.ingestion.download_matches
python -m src.ingestion.download_events

# 1.1 Télécharger Premier League, Serie A et Ligue 1 2015/2016, fusionner dans all_matches.parquet
#     (1 517 matchs) et télécharger leurs événements dans data/raw/events/
python -m src.ingestion.download_all_leagues
#     (audit de qualité des 4 ligues : notebooks/05_audit_4_ligues.ipynb)

# 1.2 Découpage anti-fuite train / test / demo (coupure au 2016-03-07) -> match_splits.parquet
python -m src.common.build_match_splits

# 1.3 Tables de tirs : shots.parquet, shots_reference.parquet, penalties.parquet
python -m src.ingestion.build_shots_table

# 1.4 Indicateurs tactiques : La Liga seule, puis les 4 ligues (1 517 matchs, 3 034 lignes)
python -m src.indicators.compute_all
python -m src.indicators.compute_all_leagues
#     (optionnel) audit du PPDA : classique vs avec pressions
python -m src.indicators.audit_ppda

# 1.5 Sensibilité des seuils de passe longue et de relance du gardien (notebook exécuté)
jupyter nbconvert --to notebook --execute --inplace notebooks/06_sensibilite_seuils.ipynb

# 1.6 Table joueur x match -> player_match_stats.parquet (affiche ses vérifications, ~3 minutes)
python -m src.ingestion.build_player_match_stats

# 1.7 Aide au choix des cibles de prévision (notebook exécuté)
jupyter nbconvert --to notebook --execute --inplace notebooks/07_choix_cibles.ipynb

# 1.8 Contrat JSON (src/common/schema.py, docs/contrat_json.md) : contrôlé par les tests

# 1.9 Dictionnaire de données -> docs/dictionnaire_donnees.md
python -m src.common.make_dictionary

# Tests unitaires (une partie est ignorée si les données ne sont pas encore générées)
pytest -v
```

Documents de référence : `docs/indicateurs.md` (les 15 indicateurs), `docs/contrat_json.md` (contrat JSON), `docs/dictionnaire_donnees.md` (tables de `data/processed/`) et `DECISIONS.md` (décisions figées).

## Partie 2 — Modèle xG maison (M1)

- **Architecture retenue** : `LogisticRegression` L2 (`C = 1.0`, `solver="lbfgs"`, sans `class_weight`), **hors pénaltys** (`37 488` tirs ; `400` pénaltys isolés dans `penalties.parquet`). Sélection effectuée **avant lecture du split `test`** par validation croisée groupée par `match_id` (`GroupKFold`, 5 plis, seed `42`). LightGBM a été écarté par règle de parcimonie (les IC 95 % bootstrap de `gbm - logreg` incluent `0` en log-loss et Brier).
- **Résultats finaux sur `test` (évaluation unique, `9 451` tirs, `945` buts)** :

| Modèle | `log_loss` | `brier` | `AUC` |
| :--- | :---: | :---: | :---: |
| `constant` (taux `train` = `9,36 %`) | `0,325297` | `0,090033` | `0,500000` |
| `baseline` (zones lissées, `m = 10`) | `0,288626` | `0,083103` | `0,747117` |
| **`logreg` (retenu, `C = 1.0`)** | **`0,267317`** | **`0,076738`** | **`0,797755`** |
| `statsbomb_ref` (référence externe) | `0,256605` | `0,073155` | `0,817731` |

- **Cohérence équipe-match vs StatsBomb (`764` lignes `test`)** : Pearson `r = 0,9307`, Spearman `ρ = 0,9315`, `MAE = 0,1907`.
- **Notebooks de référence** : `notebooks/08_xg_evaluation.ipynb` (évaluation finale et calibration) et `notebooks/09_xg_shap.ipynb` (SHAP, concepts football regroupés et courbes contrefactuelles).
- **Limites assumées** : absence de `shot_freeze_frame` (position du gardien et des défenseurs), hausse du taux de buts entre `train` (`9,36 %`) et `test` (`10,00 %`), colinéarités documentées dans `DECISIONS.md` (distance / `log1p` / `distance²`, `has_key_pass` vs modalités `"none"`, doublon `kp_through_ball` / `kp_technique_Through Ball`), périmètre hors pénaltys.

### Reproduction du pipeline Partie 2

```bash
# 2.1 Vérification de la matrice de variables (liste blanche) et des plis CV
python -m src.models.xg_features

# 2.2 Référence simple par zones lissées -> oof_baseline.parquet
python -m src.models.xg_baseline

# 2.3 Régression logistique L2 -> oof_logreg.parquet
python -m src.models.xg_logreg

# 2.4 LightGBM + test monotonie -> oof_gbm.parquet
python -m src.models.xg_gbm

# 2.5 Entraînement final sur train -> model_logreg.joblib, metadata.json
python -m src.models.xg_train
#     ATTENTION : évaluation UNIQUE sur test (refuse d'écraser metrics_test.json sans --force)
python -m src.models.xg_evaluate

# 2.6 Explicabilité SHAP (strictement sur train)
python -m src.models.xg_explain

# 2.7 Notation de tous les tirs (train=OOF, test/demo=model_logreg) + branchement indicateurs
python -m src.models.xg_score_shots
python -m src.indicators.compute_all_leagues
```

## Données et licence StatsBomb

Ce projet utilise les données publiques **StatsBomb Open Data** via la bibliothèque `statsbombpy`.  
Conformément aux conditions d'utilisation de StatsBomb Open Data (usage non commercial, recherche et éducation), **toute utilisation ou publication issue de ce dépôt doit mentionner explicitement StatsBomb comme source des données** (*Data provided by StatsBomb / StatsBomb Open Data*).

