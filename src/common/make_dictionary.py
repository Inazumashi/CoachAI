"""Generate the data dictionary `docs/dictionnaire_donnees.md` (CoachAI Step 1.9).

The script inspects every `.parquet` file of `data/processed/` and writes, for each table: path,
number of rows and columns, expected primary key (checked for uniqueness), role in the pipeline,
and a table of columns (type, missing values, min / max or cardinality, example). No dependency
beyond pandas / numpy. Nothing is written back to `data/`.

Usage: `python -m src.common.make_dictionary`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "dictionnaire_donnees.md"
EXAMPLE_MAX_CHARS = 60

# table name -> (expected primary key, role in the pipeline)
TABLE_INFO: dict[str, tuple[list[str] | None, str]] = {
    "all_matches": (
        ["match_id"],
        "Calendrier et métadonnées des 1 517 matchs des 4 ligues (étape 1.1 / téléchargement).",
    ),
    "matches_laliga_1516": (
        ["match_id"],
        "Sous-ensemble La Liga 2015/16 (380 matchs) ; référence de départ du pipeline.",
    ),
    "match_splits": (
        ["match_id"],
        "Découpage anti-fuite train / test / demo (étape 1.2), coupure au 2016-03-07.",
    ),
    "shots": (
        ["shot_id"],
        "Tirs hors penaltys avec UNIQUEMENT des variables connues avant le tir : entrée du xG maison "
        "(étape 1.3).",
    ),
    "shots_reference": (
        ["shot_id"],
        "Colonnes pendant / après le tir (dont `ref_statsbomb_xg`) : référence de comparaison, jamais "
        "une entrée de modèle (étape 1.3).",
    ),
    "penalties": (
        ["shot_id"],
        "Penaltys traités à part (identifiants, split, `is_goal`) (étape 1.3).",
    ),
    "team_match_indicators": (
        ["match_id", "team"],
        "15 indicateurs par équipe et par match, La Liga seulement (étape 17, version de référence).",
    ),
    "team_match_indicators_4ligues": (
        ["match_id", "team"],
        "15 indicateurs par équipe et par match sur les 4 ligues : table des modèles P3 à P5 (étape 1.4).",
    ),
    "player_match_stats": (
        ["match_id", "player_id"],
        "Statistiques par joueur et par match (dépendances P5, rôle des joueurs) (étape 1.6).",
    ),
}

DOC_FILES = {
    "docs/indicateurs.md": "Spécification de référence des 15 indicateurs (version 1.2) : formules, seuils, journal des modifications.",
    "docs/contrat_json.md": "Contrat JSON entre les modèles et l'agent (version 1.0) : champs, règles de validation, décimales d'affichage.",
    "docs/dictionnaire_donnees.md": "Ce fichier, généré par `python -m src.common.make_dictionary`.",
}


def escape_md(value: object, max_chars: int = EXAMPLE_MAX_CHARS) -> str:
    """Make a value safe for a Markdown table cell (no `|`, no line breaks, truncated)."""
    text = str(value).replace("\\", "\\\\").replace("|", "\\|")
    text = text.replace("\r", " ").replace("\n", " ").replace("`", "'")
    text = " ".join(text.split())
    if len(text) > max_chars:
        text = text[: max_chars - 1] + "…"
    return text


def _safe_nunique(series: pd.Series) -> int | None:
    """Cardinality of a column, or None if its values are not hashable (arrays, dicts)."""
    try:
        return int(series.nunique(dropna=True))
    except TypeError:
        return None


def fmt_int(value: int) -> str:
    """Integer with a space as thousands separator (French style)."""
    return f"{value:,}".replace(",", " ")


def _format_number(value: object) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value)


def describe_range(series: pd.Series) -> str:
    """`min / max` for numeric and date columns, otherwise the cardinality."""
    non_null = series.dropna()
    if non_null.empty:
        return "—"
    if pd.api.types.is_bool_dtype(series):
        return "2 valeurs (bool)"
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        low, high = non_null.min(), non_null.max()
        if pd.api.types.is_datetime64_any_dtype(series):
            return f"{pd.Timestamp(low).date()} / {pd.Timestamp(high).date()}"
        return f"{_format_number(low)} / {_format_number(high)}"
    count = _safe_nunique(non_null)
    return "n/a (valeurs imbriquées)" if count is None else f"{fmt_int(count)} valeurs distinctes"


def first_example(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "—"
    value = non_null.iloc[0]
    if isinstance(value, (np.ndarray, list, tuple, dict)):
        return escape_md(value.tolist() if isinstance(value, np.ndarray) else value)
    return escape_md(_format_number(value))


def column_table(df: pd.DataFrame) -> list[str]:
    """Markdown lines of the columns table of one dataframe."""
    lines = [
        "| Colonne | Type | Manquants | Min / Max ou cardinalité | Exemple |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ]
    n = len(df)
    for col in df.columns:
        series = df[col]
        try:
            missing = int(series.isna().sum())
        except (TypeError, ValueError):
            missing = 0
        pct = 100.0 * missing / n if n else 0.0
        lines.append(
            f"| `{escape_md(col)}` | {escape_md(series.dtype)} | {fmt_int(missing)} ({pct:.1f} %) | "
            f"{escape_md(describe_range(series), 80)} | {first_example(series)} |"
        )
    return lines


def key_status(df: pd.DataFrame, key: list[str] | None) -> str:
    if not key:
        return "non définie"
    if any(c not in df.columns for c in key):
        return f"`{', '.join(key)}` (colonne(s) absente(s) !)"
    unique = not df.duplicated(key).any()
    return f"`{', '.join(key)}` — {'unique' if unique else 'DOUBLONS PRÉSENTS'}"


def table_section(path: Path) -> list[str]:
    df = pd.read_parquet(path)
    name = path.stem
    key, role = TABLE_INFO.get(name, (None, "Table non référencée dans `TABLE_INFO` (à documenter)."))
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    lines = [
        f"## `{name}`",
        "",
        f"- **Chemin** : `{rel}`",
        f"- **Lignes × colonnes** : {fmt_int(len(df))} × {df.shape[1]}",
        f"- **Clé primaire attendue** : {key_status(df, key)}",
        f"- **Rôle** : {role}",
        "",
    ]
    lines += column_table(df)
    lines.append("")
    return lines


def build_markdown() -> str:
    paths = sorted(PROCESSED_DIR.glob("*.parquet"))
    order = {name: i for i, name in enumerate(TABLE_INFO)}
    paths.sort(key=lambda p: (order.get(p.stem, len(order)), p.stem))
    lines = [
        "# Dictionnaire de données — CoachAI",
        "",
        "Fichier **généré automatiquement** par `python -m src.common.make_dictionary` à partir des "
        "fichiers `.parquet` de `data/processed/` (non versionnés : ils sont reconstruits par le "
        "pipeline décrit dans le `README.md`). Ne pas l'éditer à la main.",
        "",
        "Les colonnes `Manquants` donnent le nombre et la part de valeurs nulles ; `Min / Max` vaut pour "
        "les colonnes numériques et les dates, la cardinalité pour les autres.",
        "",
        "## Sommaire",
        "",
    ]
    lines += [f"- `{p.stem}`" for p in paths]
    lines.append("")
    for path in paths:
        lines += table_section(path)
    lines += ["## Documents de référence (`docs/`)", ""]
    lines += [f"- `{name}` : {desc}" for name, desc in DOC_FILES.items()]
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    if not any(PROCESSED_DIR.glob("*.parquet")):
        raise SystemExit("Aucun fichier .parquet dans data/processed/ : lance d'abord le pipeline.")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(build_markdown(), encoding="utf-8", newline="\n")
    print(f"Écrit : {OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
