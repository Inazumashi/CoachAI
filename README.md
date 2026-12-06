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
