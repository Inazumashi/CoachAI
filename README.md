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

Une fois l'environnement virtuel activé, exécute les scripts dans cet ordre depuis la racine du dépôt :

```bash
# 1. Télécharger les matchs de La Liga 2015/2016 (380 matchs)
python -m src.ingestion.download_matches

# 2. Télécharger les événements de La Liga 2015/2016
python -m src.ingestion.download_events

# 3. Télécharger Premier League, Serie A et Ligue 1 2015/2016 + fusionner dans all_matches.parquet
python -m src.ingestion.download_all_leagues

# 4. Calculer les indicateurs tactiques sur les 380 matchs de Liga
python -m src.indicators.compute_all

# 4b. Calculer les indicateurs tactiques sur les 4 ligues (1 517 matchs, 3 034 lignes)
python -m src.indicators.compute_all_leagues

# 4c. (optionnel) Audit du PPDA : classique vs avec pressions, classement par équipe
python -m src.indicators.audit_ppda

# 5. Lancer les tests unitaires
pytest -v
```

## Données et licence StatsBomb

Ce projet utilise les données publiques **StatsBomb Open Data** via la bibliothèque `statsbombpy`.  
Conformément aux conditions d'utilisation de StatsBomb Open Data (usage non commercial, recherche et éducation), **toute utilisation ou publication issue de ce dépôt doit mentionner explicitement StatsBomb comme source des données** (*Data provided by StatsBomb / StatsBomb Open Data*).

