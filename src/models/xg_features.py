"""Feature matrix preparation and leakage-free CV folds for the xG model (Step 2.1).

Strictly uses ONLY pre-shot columns from `data/processed/shots.parquet`.
No column from `shots_reference.parquet`, no identifier, and no team/player metadata
may enter the feature matrix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SHOTS_PATH = PROJECT_ROOT / "data" / "processed" / "shots.parquet"

# Explicit whitelist of pre-shot features (22 features total)
NUMERIC_FEATURES: List[str] = [
    "distance_to_goal",
    "shot_angle",
    "x",
    "y",
    "kp_length",
    "kp_angle",
]

BOOLEAN_FEATURES: List[str] = [
    "shot_first_time",
    "under_pressure",
    "shot_follows_dribble",
    "has_key_pass",
    "kp_cross",
    "kp_cut_back",
    "kp_through_ball",
    "kp_switch",
]

CATEGORICAL_FEATURES: List[str] = [
    "shot_body_part",
    "shot_technique",
    "shot_type",
    "play_pattern",
    "kp_height",
    "kp_technique",
    "kp_type",
    "kp_body_part",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES

# Explicit blacklist: identifiers, target, split, and post-shot reference columns
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        # Identifiers & metadata
        "shot_id",
        "match_id",
        "match_date",
        "competition_id",
        "team",
        "opponent",
        "player",
        "split",
        "is_goal",
        # Reference (during / post-shot) columns
        "ref_statsbomb_xg",
        "shot_statsbomb_xg",
        "shot_outcome",
        "shot_end_location",
        "shot_deflected",
        "shot_saved_off_target",
        "shot_saved_to_post",
        "shot_redirect",
        "shot_aerial_won",
        "shot_one_on_one",
        "shot_open_goal",
        "shot_freeze_frame",
    }
)

RARE_CATEGORY_THRESHOLD = 50
OTHER_CATEGORY_LABEL = "Other"


def assert_no_forbidden_columns(columns: Iterable[str]) -> None:
    """Raise AssertionError if any forbidden column is present in `columns`."""
    col_set = set(columns)
    bad = sorted(col_set & FORBIDDEN_COLUMNS)
    assert not bad, f"Colonnes interdites détectées dans la matrice X : {bad}"


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group rare categorical values (< min_count on fit data) into `other_label`.

    Fitted strictly inside each CV fold so validation-fold counts never leak
    into the grouping decision.
    """

    def __init__(
        self,
        min_count: int = RARE_CATEGORY_THRESHOLD,
        other_label: str = OTHER_CATEGORY_LABEL,
    ) -> None:
        self.min_count = min_count
        self.other_label = other_label

    def fit(self, X: object, y: object = None) -> "RareCategoryGrouper":
        arr = self._to_2d_object(X)
        n_cols = arr.shape[1]
        self.frequent_categories_: List[set[str]] = []
        self.rare_categories_: List[dict[str, int]] = []

        for j in range(n_cols):
            col_vals = pd.Series(arr[:, j], dtype="object").fillna("none").astype(str)
            counts = col_vals.value_counts()
            freq = set(counts[counts >= self.min_count].index.tolist())
            rare = counts[counts < self.min_count].to_dict()
            self.frequent_categories_.append(freq)
            self.rare_categories_.append({str(k): int(v) for k, v in rare.items()})

        return self

    def transform(self, X: object) -> np.ndarray:
        arr = self._to_2d_object(X)
        out = np.empty_like(arr, dtype=object)
        for j in range(arr.shape[1]):
            freq = self.frequent_categories_[j]
            col_vals = pd.Series(arr[:, j], dtype="object").fillna("none").astype(str)
            out[:, j] = np.where(col_vals.isin(freq), col_vals.to_numpy(), self.other_label)
        return out

    def get_feature_names_out(
        self, input_features: Optional[Sequence[str]] = None
    ) -> np.ndarray:
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        return np.asarray([f"x{i}" for i in range(len(self.frequent_categories_))], dtype=object)

    @staticmethod
    def _to_2d_object(X: object) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            arr = X.to_numpy(dtype=object)
        else:
            arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr


class BoolToFloat(BaseEstimator, TransformerMixin):
    """Convert boolean/object indicator columns to float64 (0.0 / 1.0)."""

    def fit(self, X: object, y: object = None) -> "BoolToFloat":
        if isinstance(X, pd.DataFrame):
            self.n_features_in_ = X.shape[1]
        else:
            arr = np.asarray(X)
            self.n_features_in_ = arr.shape[1] if arr.ndim == 2 else 1
        return self

    def transform(self, X: object) -> np.ndarray:
        df = pd.DataFrame(X)
        return df.fillna(False).astype(bool).astype(np.float64).to_numpy()

    def get_feature_names_out(
        self, input_features: Optional[Sequence[str]] = None
    ) -> np.ndarray:
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        return np.asarray([f"b{i}" for i in range(self.n_features_in_)], dtype=object)


def make_preprocessor(
    scale_numeric: bool = False,
    min_category_count: int = RARE_CATEGORY_THRESHOLD,
) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for xG features.

    Must be fitted INSIDE each CV fold (never on all train before CV).
    - Numeric (`kp_length`, `kp_angle` missing when `has_key_pass == False`):
      neutral constant imputation with `0.0`, optional `StandardScaler`.
    - Boolean: cast to float 0.0 / 1.0 (`has_key_pass` preserved as indicator).
    - Categorical: impute missing with `"none"`, group rare categories (< threshold)
      into `"Other"`, then `OneHotEncoder(handle_unknown="ignore")`.
    """
    num_steps: List[Tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    bool_pipe = Pipeline(
        [
            ("to_float", BoolToFloat()),
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ]
    )

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="none")),
            ("rare", RareCategoryGrouper(min_count=min_category_count)),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("bool", bool_pipe, BOOLEAN_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_design(
    split: str,
    preprocessor: Optional[ColumnTransformer] = None,
    shots_path: Path = SHOTS_PATH,
) -> Tuple[pd.DataFrame | np.ndarray, pd.Series, pd.Series]:
    """Load `shots.parquet` filtered to `split` and return `(X, y, groups)`.

    - If `preprocessor` is None: returns raw `X` DataFrame with ONLY whitelisted columns.
    - If `preprocessor` is provided (already fitted on train): returns `preprocessor.transform(X)`.
    - Always asserts that no forbidden column enters `X`.
    """
    if split not in {"train", "test", "demo"}:
        raise ValueError(f"split invalide : {split!r} (attendu: 'train', 'test' ou 'demo').")

    df = pd.read_parquet(shots_path)
    sub = df[df["split"] == split].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"Aucun tir trouvé pour split={split!r}.")

    # Select strictly from the explicit whitelist
    X_raw = sub[ALL_FEATURES].copy()
    assert_no_forbidden_columns(X_raw.columns)

    y = sub["is_goal"].astype(int).copy()
    groups = sub["match_id"].astype(int).copy()

    if preprocessor is not None:
        return preprocessor.transform(X_raw), y, groups

    return X_raw, y, groups


def make_cv_folds(
    train_groups: pd.Series | pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build deterministic GroupKFold splits grouped by `match_id` on shuffled match order.

    Accepts either a `match_id` Series or a DataFrame containing a `match_id` column.
    Returns a list of `(train_idx, val_idx)` positional index arrays.
    """
    if isinstance(train_groups, pd.DataFrame):
        if "match_id" not in train_groups.columns:
            raise ValueError("La DataFrame passée à make_cv_folds doit contenir 'match_id'.")
        match_ids = train_groups["match_id"].to_numpy()
    else:
        match_ids = np.asarray(train_groups)

    unique_matches = np.unique(match_ids)
    rng = np.random.default_rng(seed)
    shuffled_matches = unique_matches.copy()
    rng.shuffle(shuffled_matches)

    # Remap match_ids to shuffled integer order so GroupKFold sees randomized match groups
    match_to_order = {int(mid): idx for idx, mid in enumerate(shuffled_matches)}
    ordered_groups = np.array([match_to_order[int(mid)] for mid in match_ids], dtype=int)

    gkf = GroupKFold(n_splits=n_splits)
    dummy_X = np.zeros(len(match_ids))
    return [(tr_idx, va_idx) for tr_idx, va_idx in gkf.split(dummy_X, groups=ordered_groups)]


def print_feature_report(shots_path: Path = SHOTS_PATH, n_splits: int = 5, seed: int = 42) -> None:
    """Print Step 2.1 summary report for shots splits, rare grouping, encoding, and CV folds."""
    df = pd.read_parquet(shots_path)

    print("=== 1. TIRS ET TAUX DE BUTS PAR SPLIT ===")
    for sp in ("train", "test", "demo"):
        sub = df[df["split"] == sp]
        print(
            f"  - {sp:5s} : {len(sub):5d} tirs | {sub['match_id'].nunique():4d} matchs | "
            f"taux de buts = {sub['is_goal'].mean() * 100:.2f} % ({int(sub['is_goal'].sum())})"
        )

    X_train, y_train, groups_train = build_design("train", shots_path=shots_path)
    print(f"\n=== 2. MATRICE BRUTE TRAIN ===")
    print(f"  - Dimensions X_train (avant encodage) : {X_train.shape[0]} × {X_train.shape[1]}")
    print(f"  - Valeurs manquantes kp_length / kp_angle : {int(X_train['kp_length'].isna().sum())} / {int(X_train['kp_angle'].isna().sum())}")

    # Fit preprocessor on train strictly for informational reporting
    prep = make_preprocessor(scale_numeric=False, min_category_count=RARE_CATEGORY_THRESHOLD)
    X_enc = prep.fit_transform(X_train)

    print(f"\n=== 3. MODALITÉS RARES REGROUPÉES EN '{OTHER_CATEGORY_LABEL}' SUR TRAIN (< {RARE_CATEGORY_THRESHOLD} tirs, informatif) ===")
    rare_grouper: RareCategoryGrouper = prep.named_transformers_["cat"].named_steps["rare"]
    for col, rare_dict in zip(CATEGORICAL_FEATURES, rare_grouper.rare_categories_):
        if rare_dict:
            formatted = ", ".join(f"{k} ({v})" for k, v in sorted(rare_dict.items(), key=lambda kv: -kv[1]))
            print(f"  - {col:16s} : {formatted}")
        else:
            print(f"  - {col:16s} : aucune")

    print(f"\n=== 4. MATRICE ENCODÉE TRAIN ===")
    print(f"  - Dimensions X_train encodé : {X_enc.shape[0]} × {X_enc.shape[1]}")
    print(f"  - NaN résiduels après encodage : {int(np.isnan(X_enc).sum())}")

    print(f"\n=== 5. PLIS DE VALIDATION CROISÉE GROUPÉE (GroupKFold n={n_splits}, seed={seed}) ===")
    folds = make_cv_folds(groups_train, n_splits=n_splits, seed=seed)
    for i, (tr_idx, va_idx) in enumerate(folds, start=1):
        tr_matches = set(groups_train.iloc[tr_idx].tolist())
        va_matches = set(groups_train.iloc[va_idx].tolist())
        assert tr_matches.isdisjoint(va_matches), f"Fuite de match dans le pli {i}!"
        print(
            f"  - Pli {i} : val={len(va_idx):5d} tirs ({len(va_matches):3d} matchs) | "
            f"taux de buts val = {y_train.iloc[va_idx].mean() * 100:.2f} % "
            f"({int(y_train.iloc[va_idx].sum())})"
        )


if __name__ == "__main__":
    print_feature_report()
