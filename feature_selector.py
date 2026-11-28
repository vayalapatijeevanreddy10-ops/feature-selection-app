"""
Core machine learning feature selection and auditing engine.

Supports both Classification and Regression targets on arbitrary tabular CSV datasets.
Computes multiple complementary importance metrics, aggregates them into a consensus
score, detects multicollinearity/redundancy, and validates selected subsets via CV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import (
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler


@dataclass
class AuditReport:
    n_rows: int
    n_cols: int
    n_numeric: int
    n_categorical: int
    missing_cells_pct: float
    duplicate_rows: int
    constant_cols: List[str]
    high_missing_cols: List[Tuple[str, float]]
    id_like_cols: List[str]


def detect_problem_type(y: pd.Series) -> str:
    """Infer whether the target variable represents Classification or Regression."""
    y_clean = y.dropna()
    if y_clean.empty:
        return "Classification"

    if pd.api.types.is_bool_dtype(y_clean) or pd.api.types.is_object_dtype(y_clean) or isinstance(
        y_clean.dtype, pd.CategoricalDtype
    ):
        return "Classification"

    if pd.api.types.is_numeric_dtype(y_clean):
        n_unique = y_clean.nunique()
        # Integer-like with few unique values is typically classification
        if n_unique <= 20 and (n_unique / max(len(y_clean), 1)) < 0.05:
            if np.all(np.isclose(y_clean % 1, 0)):
                return "Classification"
        if n_unique <= 2:
            return "Classification"
        return "Regression"

    return "Classification"


def audit_dataset(
    df: pd.DataFrame,
    target_col: str,
    missing_threshold: float = 0.5,
) -> AuditReport:
    """Inspect dataset health and flag problematic feature columns."""
    feature_cols = [c for c in df.columns if c != target_col]
    n_rows = len(df)
    n_cols = len(feature_cols)

    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in numeric_cols]

    total_cells = max(n_rows * max(n_cols, 1), 1)
    missing_cells_pct = float(df[feature_cols].isna().sum().sum() / total_cells * 100.0)
    duplicate_rows = int(df.duplicated().sum())

    constant_cols: List[str] = []
    high_missing_cols: List[Tuple[str, float]] = []
    id_like_cols: List[str] = []

    for col in feature_cols:
        series = df[col]
        miss_ratio = float(series.isna().mean())
        if miss_ratio >= missing_threshold:
            high_missing_cols.append((col, round(miss_ratio * 100, 1)))

        n_unique = series.dropna().nunique()
        if n_unique <= 1:
            constant_cols.append(col)
        elif not pd.api.types.is_numeric_dtype(series):
            # High-cardinality string column (e.g. Name, UUID, URL, ID)
            if n_rows > 20 and (n_unique / max(series.dropna().shape[0], 1)) > 0.9:
                id_like_cols.append(col)
        else:
            # Numeric column named like an ID with strictly unique monotonic values
            col_lower = col.lower()
            if (col_lower == "id" or col_lower.endswith("_id") or col_lower.startswith("id_")) and n_unique == n_rows:
                id_like_cols.append(col)

    return AuditReport(
        n_rows=n_rows,
        n_cols=n_cols,
        n_numeric=len(numeric_cols),
        n_categorical=len(cat_cols),
        missing_cells_pct=round(missing_cells_pct, 2),
        duplicate_rows=duplicate_rows,
        constant_cols=constant_cols,
        high_missing_cols=high_missing_cols,
        id_like_cols=id_like_cols,
    )


def _normalize_scores(values: np.ndarray) -> np.ndarray:
    """Scale non-negative importance array to [0, 100]."""
    arr = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.abs(arr)
    max_val = arr.max() if len(arr) > 0 else 0.0
    if max_val <= 1e-12:
        return np.zeros_like(arr)
    return (arr / max_val) * 100.0


def _prepare_xy(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    excluded_cols: Optional[List[str]] = None,
    max_rows: int = 15000,
) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str]]:
    """
    Clean target, impute & encode features into a numeric DataFrame aligned 1-to-1
    with original feature column names.
    """
    excluded = set(excluded_cols or [])
    excluded.add(target_col)
    feature_cols = [c for c in df.columns if c not in excluded]

    work_df = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    if len(work_df) > max_rows:
        if problem_type == "Classification":
            try:
                work_df, _ = train_test_split(
                    work_df, train_size=max_rows, stratify=work_df[target_col], random_state=42
                )
            except ValueError:
                work_df = work_df.sample(n=max_rows, random_state=42)
        else:
            work_df = work_df.sample(n=max_rows, random_state=42)

    y_raw = work_df[target_col]
    if problem_type == "Classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        valid_mask = ~np.isnan(y)
        work_df = work_df.loc[valid_mask]
        y = y[valid_mask]

    X_raw = work_df[feature_cols].copy()
    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in numeric_cols]

    X_encoded = pd.DataFrame(index=X_raw.index)

    if numeric_cols:
        num_imputer = SimpleImputer(strategy="median")
        num_vals = num_imputer.fit_transform(X_raw[numeric_cols])
        for i, col in enumerate(numeric_cols):
            X_encoded[col] = num_vals[:, i]

    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        cat_vals = cat_imputer.fit_transform(X_raw[cat_cols].astype(str))
        ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        cat_enc = ord_enc.fit_transform(cat_vals)
        for i, col in enumerate(cat_cols):
            X_encoded[col] = cat_enc[:, i]

    # Preserve original column order
    X_encoded = X_encoded[feature_cols]
    return X_encoded, y, numeric_cols, cat_cols


def compute_feature_importance(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    excluded_cols: Optional[List[str]] = None,
    run_permutation: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute multi-method feature importance scores and return:
    1. results_df: ranked table of features with per-method normalized scores, consensus score, and tier
    2. X_encoded: preprocessed feature matrix used for correlation/collinearity analysis
    """
    X_encoded, y, numeric_cols, cat_cols = _prepare_xy(
        df=df,
        target_col=target_col,
        problem_type=problem_type,
        excluded_cols=excluded_cols,
    )

    feature_names = X_encoded.columns.tolist()
    if not feature_names or len(X_encoded) < 10:
        raise ValueError("Not enough valid rows or feature columns after cleaning to compute importance.")

    if problem_type == "Classification" and len(np.unique(y)) < 2:
        raise ValueError("Target variable has fewer than 2 unique classes.")

    X_arr = X_encoded.to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_arr)

    # 1. Random Forest / Extra Trees Importance (MDI)
    if problem_type == "Classification":
        rf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1)
    else:
        rf = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1)
    rf.fit(X_arr, y)
    rf_raw = rf.feature_importances_
    rf_norm = _normalize_scores(rf_raw)

    # 2. Permutation Importance on Validation Split
    perm_norm = np.zeros(len(feature_names))
    if run_permutation and len(X_arr) >= 30:
        stratify_arg = y if (problem_type == "Classification" and np.min(np.bincount(y)) >= 2) else None
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_arr, y, test_size=0.25, random_state=random_state, stratify=stratify_arg
        )
        if problem_type == "Classification":
            et = ExtraTreesClassifier(n_estimators=100, max_depth=12, random_state=random_state, n_jobs=-1)
        else:
            et = ExtraTreesRegressor(n_estimators=100, max_depth=12, random_state=random_state, n_jobs=-1)
        et.fit(X_tr, y_tr)
        perm = permutation_importance(et, X_val, y_val, n_repeats=5, random_state=random_state, n_jobs=-1)
        perm_raw = np.maximum(perm.importances_mean, 0.0)
        perm_norm = _normalize_scores(perm_raw)

    # 3. Mutual Information (non-linear dependency)
    discrete_mask = [col in cat_cols for col in feature_names]
    if problem_type == "Classification":
        mi_raw = mutual_info_classif(X_arr, y, discrete_features=discrete_mask, random_state=random_state)
    else:
        mi_raw = mutual_info_regression(X_arr, y, discrete_features=discrete_mask, random_state=random_state)
    mi_norm = _normalize_scores(mi_raw)

    # 4. Statistical F-test (ANOVA / F-regression)
    if problem_type == "Classification":
        f_raw, p_vals = f_classif(X_scaled, y)
    else:
        f_raw, p_vals = f_regression(X_scaled, y)
    f_raw = np.nan_to_num(f_raw, nan=0.0, posinf=0.0, neginf=0.0)
    p_vals = np.nan_to_num(p_vals, nan=1.0)
    f_norm = _normalize_scores(f_raw)

    # 5. L1 Regularized Linear Model (Sparse Selection)
    try:
        if problem_type == "Classification":
            l1_model = LogisticRegression(
                l1_ratio=1.0, solver="liblinear", C=0.5, max_iter=500, random_state=random_state
            )
            l1_model.fit(X_scaled, y)
            l1_raw = np.mean(np.abs(l1_model.coef_), axis=0)
        else:
            l1_model = LassoCV(cv=3, random_state=random_state, max_iter=1000)
            l1_model.fit(X_scaled, y)
            l1_raw = np.abs(l1_model.coef_)
        l1_norm = _normalize_scores(l1_raw)
    except Exception:
        l1_norm = np.zeros(len(feature_names))

    # 6. Direct Correlation with Target
    corr_raw = np.array([
        np.corrcoef(X_arr[:, i], y)[0, 1] if np.std(X_arr[:, i]) > 1e-12 and np.std(y) > 1e-12 else 0.0
        for i in range(len(feature_names))
    ])
    corr_raw = np.nan_to_num(corr_raw, nan=0.0)

    # Consensus Score (weighted average across complementary families)
    if run_permutation and np.any(perm_norm > 0):
        consensus = (
            0.25 * rf_norm
            + 0.25 * perm_norm
            + 0.20 * mi_norm
            + 0.15 * f_norm
            + 0.15 * l1_norm
        )
        method_matrix = np.vstack([rf_norm, perm_norm, mi_norm, f_norm, l1_norm])
    else:
        consensus = (
            0.35 * rf_norm
            + 0.25 * mi_norm
            + 0.20 * f_norm
            + 0.20 * l1_norm
        )
        method_matrix = np.vstack([rf_norm, mi_norm, f_norm, l1_norm])

    # Agreement: how many methods give this feature >= 25/100 normalized score
    method_votes = np.sum(method_matrix >= 25.0, axis=0)
    total_methods = method_matrix.shape[0]

    # Recommendation Tier
    tiers: List[str] = []
    for score, p_val in zip(consensus, p_vals):
        if score >= 45 or (score >= 30 and p_val < 0.01):
            tiers.append("Essential")
        elif score >= 15:
            tiers.append("Useful")
        else:
            tiers.append("Low / Drop")

    results_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Type": ["Numeric" if c in numeric_cols else "Categorical" for c in feature_names],
            "Consensus Score": np.round(consensus, 1),
            "Recommendation": tiers,
            "Random Forest": np.round(rf_norm, 1),
            "Permutation": np.round(perm_norm, 1),
            "Mutual Info": np.round(mi_norm, 1),
            "F-Test": np.round(f_norm, 1),
            "L1 Linear": np.round(l1_norm, 1),
            "Target Corr": np.round(corr_raw, 3),
            "p-value": np.round(p_vals, 5),
            "Method Votes": [f"{int(v)}/{total_methods}" for v in method_votes],
        }
    )

    results_df = results_df.sort_values(by="Consensus Score", ascending=False).reset_index(drop=True)
    results_df.insert(0, "Rank", range(1, len(results_df) + 1))

    return results_df, X_encoded


def detect_multicollinearity(
    X_encoded: pd.DataFrame,
    results_df: pd.DataFrame,
    threshold: float = 0.85,
) -> pd.DataFrame:
    """
    Identify pairs of features with |correlation| >= threshold and recommend keeping
    the feature with the higher Consensus Score.
    """
    if X_encoded.shape[1] < 2:
        return pd.DataFrame()

    corr_matrix = X_encoded.corr().abs()
    score_map: Dict[str, float] = dict(zip(results_df["Feature"], results_df["Consensus Score"]))

    rows = []
    cols = corr_matrix.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_matrix.iloc[i, j])
            if np.isnan(val) or val < threshold:
                continue
            f1, f2 = cols[i], cols[j]
            s1, s2 = score_map.get(f1, 0.0), score_map.get(f2, 0.0)
            keep_feat, drop_feat = (f1, f2) if s1 >= s2 else (f2, f1)
            rows.append(
                {
                    "Feature A": f1,
                    "Feature B": f2,
                    "|Correlation|": round(val, 3),
                    "Keep (Higher Score)": keep_feat,
                    "Suggested Drop": drop_feat,
                }
            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(by="|Correlation|", ascending=False).reset_index(drop=True)


def evaluate_subset_cv(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    problem_type: str,
    excluded_cols: Optional[List[str]] = None,
    cv_folds: int = 5,
) -> Dict[str, float | str | int]:
    """
    Benchmark Cross-Validation model performance using ALL features vs SELECTED features.
    """
    X_all, y, _, _ = _prepare_xy(df, target_col, problem_type, excluded_cols=excluded_cols, max_rows=8000)
    valid_selected = [f for f in selected_features if f in X_all.columns]
    if not valid_selected:
        raise ValueError("No valid selected features available for benchmarking.")

    X_sel = X_all[valid_selected]
    folds = min(cv_folds, max(2, len(X_all) // 10))

    if problem_type == "Classification":
        min_class_count = int(np.min(np.bincount(y)))
        folds = max(2, min(folds, min_class_count))
        model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        scoring = "accuracy"
        metric_name = "Accuracy"
    else:
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        scoring = "r2"
        metric_name = "R² Score"

    pipe_all = Pipeline([("scaler", StandardScaler()), ("model", model)])
    pipe_sel = Pipeline([("scaler", StandardScaler()), ("model", model)])

    # n_jobs=1 here is deliberate. n_jobs=-1 makes joblib launch `folds`
    # separate loky worker *processes*, each importing its own pandas and
    # sklearn (~150MB apiece), and the RandomForest below also asks for
    # n_jobs=-1 threads inside every worker. On Streamlit Community Cloud's
    # small containers that spike gets the app SIGKILLed, which surfaces as
    # the full-page "Oh no. Error running app." — an exception no
    # `except Exception` in app.py can catch. The benchmarked datasets are
    # tiny, so serial folds cost well under a second while the forest still
    # gets thread parallelism from its own n_jobs.
    scores_all = cross_val_score(pipe_all, X_all, y, cv=folds, scoring=scoring, n_jobs=1)
    scores_sel = cross_val_score(pipe_sel, X_sel, y, cv=folds, scoring=scoring, n_jobs=1)

    all_mean = float(np.mean(scores_all))
    sel_mean = float(np.mean(scores_sel))
    reduction_pct = (1.0 - len(valid_selected) / max(X_all.shape[1], 1)) * 100.0

    return {
        "metric_name": metric_name,
        "cv_folds": folds,
        "all_features_count": X_all.shape[1],
        "selected_features_count": len(valid_selected),
        "all_score": round(all_mean, 4),
        "selected_score": round(sel_mean, 4),
        "delta": round(sel_mean - all_mean, 4),
        "reduction_pct": round(reduction_pct, 1),
    }
