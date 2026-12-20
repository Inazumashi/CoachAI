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

## Données et licence StatsBomb

Ce projet utilise les données publiques **StatsBomb Open Data** via la bibliothèque `statsbombpy`.  
Conformément aux conditions d'utilisation de StatsBomb Open Data (usage non commercial, recherche et éducation), **toute utilisation ou publication issue de ce dépôt doit mentionner explicitement StatsBomb comme source des données** (*Data provided by StatsBomb / StatsBomb Open Data*).

