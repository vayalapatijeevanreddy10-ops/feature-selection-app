"""
Input Feature (Columns) Selection App for Machine Learning Model Building.

Upload a CSV dataset, choose the target variable, and discover which input
features carry real predictive signal using an ensemble of statistical,
tree-based, information-theoretic, and regularized linear methods.
"""

import json
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from feature_selector import (
    audit_dataset,
    compute_feature_importance,
    detect_multicollinearity,
    detect_problem_type,
    evaluate_subset_cv,
)
from sample_data import get_sample_dataset

st.set_page_config(
    page_title="ML Feature Selection Studio",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for crisp cards and badges
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 0.75rem 1rem;
        border-radius: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """Read CSV bytes with automatic encoding and delimiter fallback."""
    from io import BytesIO

    # Sniff the BOM before falling back through codecs. UTF-16/UTF-32 bytes
    # decode without raising under every single-byte codec (latin-1 never
    # fails), so appending "utf-16" to a plain fallback list is unreachable
    # and those files come back as garbage rows instead of an error.
    if file_bytes.startswith((b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00")):
        encodings = ("utf-32", "utf-8", "cp1252", "latin1")
    elif file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16", "utf-8", "cp1252", "latin1")
    elif file_bytes.startswith(b"\xef\xbb\xbf"):
        encodings = ("utf-8-sig", "utf-8", "cp1252", "latin1")
    else:
        encodings = ("utf-8", "cp1252", "latin1")

    last_exc: Optional[Exception] = None
    for encoding in encodings:
        try:
            df = pd.read_csv(BytesIO(file_bytes), encoding=encoding)
            if df.shape[1] == 1:
                df_auto = pd.read_csv(BytesIO(file_bytes), encoding=encoding, sep=None, engine="python")
                if df_auto.shape[1] > 1:
                    return df_auto
            return df
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    raise ValueError(f"Unsupported file encoding: {last_exc}")


@st.cache_data(show_spinner=False)
def cached_importance(
    df,
    target_col: str,
    problem_type: str,
    excluded_cols: Tuple[str, ...],
    run_permutation: bool,
):
    return compute_feature_importance(
        df=df,
        target_col=target_col,
        problem_type=problem_type,
        excluded_cols=list(excluded_cols),
        run_permutation=run_permutation,
    )


def main():
    st.title("🎯 Input Feature Selection Studio")
    st.caption(
        "Identify which columns in your CSV truly matter for predicting your target variable "
        "before training your Machine Learning model."
    )

    # ------------------------------------------------------------------
    # Sidebar: Input Data & Configuration
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Input Data")
        data_source = st.radio(
            "Choose data source",
            ["Upload CSV", "Use Sample Dataset"],
            horizontal=True,
        )

        df: Optional[pd.DataFrame] = None
        default_target: Optional[str] = None

        if data_source == "Upload CSV":
            uploaded = st.file_uploader("Upload your dataset (.csv)", type=["csv"])
            if uploaded is not None:
                try:
                    df = load_csv(uploaded.getvalue())
                except Exception as exc:
                    st.error(f"Could not read CSV: {exc}")
                    st.stop()
        else:
            sample_name = st.selectbox(
                "Select a sample dataset",
                [
                    "House Prices (Regression)",
                    "Customer Churn (Classification)",
                    "Breast Cancer (Classification)",
                    "Diabetes Progression (Regression)",
                ],
            )
            df, default_target = get_sample_dataset(sample_name)

        if df is None or df.empty:
            st.info("Upload a CSV file or select a sample dataset to get started.")
            st.stop()

        if df.shape[1] < 2:
            st.error("Dataset must contain at least 2 columns (1 feature + 1 target).")
            st.stop()

        st.header("2. Target Variable")
        cols = df.columns.tolist()
        default_idx = cols.index(default_target) if default_target in cols else len(cols) - 1
        target_col = st.selectbox("Select target column (y)", cols, index=default_idx)

        inferred_type = detect_problem_type(df[target_col])
        problem_type = st.radio(
            "ML Problem Type",
            ["Classification", "Regression"],
            index=0 if inferred_type == "Classification" else 1,
            help=f"Auto-detected as **{inferred_type}** based on target column values.",
        )

        st.header("3. Analysis Settings")
        missing_thresh = st.slider(
            "Flag columns missing ≥ (%)",
            min_value=10,
            max_value=95,
            value=50,
            step=5,
        ) / 100.0

        corr_thresh = st.slider(
            "Multicollinearity threshold |r|",
            min_value=0.60,
            max_value=0.98,
            value=0.85,
            step=0.05,
        )

        run_perm = st.checkbox(
            "Include Permutation Importance",
            value=True,
            help="Measures drop in validation score when each feature is shuffled. Unbiased by high cardinality.",
        )

    # ------------------------------------------------------------------
    # Data Audit & Auto-Exclusion Controls
    # ------------------------------------------------------------------
    audit = audit_dataset(df, target_col=target_col, missing_threshold=missing_thresh)
    auto_flagged = sorted(
        set(audit.constant_cols + [c for c, _ in audit.high_missing_cols] + audit.id_like_cols)
    )

    with st.sidebar:
        st.header("4. Pre-Filter Columns")
        excluded_cols = st.multiselect(
            "Exclude columns from analysis",
            options=[c for c in df.columns if c != target_col],
            default=auto_flagged,
            help="Constant, high-missing, and ID-like columns are auto-selected to prevent noise.",
        )

    # ------------------------------------------------------------------
    # Compute Feature Importance
    # ------------------------------------------------------------------
    try:
        with st.spinner("Evaluating features across 5 complementary ML & statistical methods..."):
            results_df, X_encoded = cached_importance(
                df=df,
                target_col=target_col,
                problem_type=problem_type,
                excluded_cols=tuple(sorted(excluded_cols)),
                run_permutation=run_perm,
            )
    except Exception as exc:
        st.error(f"Feature importance analysis failed: {exc}")
        st.stop()

    essential_features = results_df.loc[results_df["Recommendation"] == "Essential", "Feature"].tolist()
    useful_features = results_df.loc[results_df["Recommendation"] == "Useful", "Feature"].tolist()
    drop_features = results_df.loc[results_df["Recommendation"] == "Low / Drop", "Feature"].tolist()
    collinear_df = detect_multicollinearity(X_encoded, results_df, threshold=corr_thresh)

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows × Features", f"{audit.n_rows:,} × {len(results_df)}")
    k2.metric("Essential Features", len(essential_features), help="High consensus score across methods")
    k3.metric("Useful Features", len(useful_features), help="Moderate signal; test with CV")
    k4.metric("Low / Redundant", len(drop_features) + len(excluded_cols), help="Weak signal or pre-filtered")

    # ------------------------------------------------------------------
    # Main Workspace Tabs
    # ------------------------------------------------------------------
    tab_rank, tab_corr, tab_audit, tab_export = st.tabs(
        [
            "🏆 Feature Importance",
            "🔗 Correlation & Redundancy",
            "🩺 Data Audit",
            "🧪 Validate & Export",
        ]
    )

    # ==================== TAB 1: FEATURE IMPORTANCE ====================
    with tab_rank:
        st.subheader(f"Which features matter most for `{target_col}` ({problem_type})?")

        if essential_features:
            st.success(
                f"**Recommended Core Features ({len(essential_features)}):** "
                + ", ".join(f"`{f}`" for f in essential_features)
            )
        else:
            st.warning(
                "No single feature crossed the Essential threshold; consider keeping the top-ranked "
                "Useful features and testing them in the **Validate & Export** tab."
            )

        color_map = {
            "Essential": "#16a34a",
            "Useful": "#2563eb",
            "Low / Drop": "#9ca3af",
        }
        plot_df = results_df.sort_values("Consensus Score", ascending=True)
        fig_bar = px.bar(
            plot_df,
            x="Consensus Score",
            y="Feature",
            color="Recommendation",
            orientation="h",
            color_discrete_map=color_map,
            text="Consensus Score",
            hover_data=["Type", "Method Votes", "Target Corr", "p-value"],
            title="Consensus Feature Importance Ranking (0–100 Scale)",
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(
            height=max(380, min(850, 32 * len(plot_df) + 120)),
            yaxis_title="",
            xaxis_range=[0, 112],
            legend_title="Tier",
            margin=dict(l=10, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_bar, width="stretch")

        st.markdown("### Multi-Method Agreement Matrix")
        st.caption(
            "Normalized scores (0–100) from each algorithm family. Features that score high across "
            "multiple independent methods are the most reliable predictors."
        )
        method_cols = ["Random Forest", "Mutual Info", "F-Test", "L1 Linear"]
        if run_perm:
            method_cols.insert(1, "Permutation")

        top_n = min(20, len(results_df))
        heat_df = results_df.head(top_n).set_index("Feature")[method_cols]
        fig_heat = px.imshow(
            heat_df,
            text_auto=".0f",
            color_continuous_scale="Blues",
            aspect="auto",
            title=f"Method-by-Method Score Breakdown (Top {top_n} Features)",
        )
        fig_heat.update_layout(height=max(320, 28 * top_n + 100), margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_heat, width="stretch")

        st.markdown("### Detailed Feature Scoring Table")
        st.dataframe(
            results_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Consensus Score": st.column_config.ProgressColumn(
                    "Consensus Score", format="%.1f", min_value=0, max_value=100
                ),
                "p-value": st.column_config.NumberColumn("p-value", format="%.5f"),
            },
        )

    # ==================== TAB 2: CORRELATION & REDUNDANCY ====================
    with tab_corr:
        st.subheader("Target Correlation & Multicollinearity Check")
        c_left, c_right = st.columns([1, 1])

        with c_left:
            corr_df = results_df[["Feature", "Target Corr"]].sort_values("Target Corr", ascending=True)
            corr_df["Direction"] = np.where(corr_df["Target Corr"] >= 0, "Positive", "Negative")
            fig_tcorr = px.bar(
                corr_df,
                x="Target Corr",
                y="Feature",
                color="Direction",
                orientation="h",
                color_discrete_map={"Positive": "#0ea5e9", "Negative": "#f97316"},
                title=f"Linear Correlation with `{target_col}`",
            )
            fig_tcorr.update_layout(height=max(360, 28 * len(corr_df) + 100), yaxis_title="")
            st.plotly_chart(fig_tcorr, width="stretch")

        with c_right:
            top_corr_feats = results_df["Feature"].head(min(15, len(results_df))).tolist()
            if len(top_corr_feats) >= 2:
                feat_corr_mat = X_encoded[top_corr_feats].corr()
                fig_fcorr = px.imshow(
                    feat_corr_mat,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title=f"Feature-to-Feature Correlation (Top {len(top_corr_feats)})",
                )
                fig_fcorr.update_layout(height=max(360, 28 * len(top_corr_feats) + 100))
                st.plotly_chart(fig_fcorr, width="stretch")

        st.markdown(f"### Multicollinearity Alerts (|r| ≥ {corr_thresh:.2f})")
        if collinear_df.empty:
            st.success(f"No highly collinear feature pairs found above |r| = {corr_thresh:.2f}.")
        else:
            st.warning(
                f"Found **{len(collinear_df)}** redundant pair(s). Keeping both can destabilize linear models "
                "and dilute tree feature importance."
            )
            st.dataframe(collinear_df, width="stretch", hide_index=True)

    # ==================== TAB 3: DATA AUDIT ====================
    with tab_audit:
        st.subheader("Dataset Health & Pre-Filtering Report")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Numeric Columns", audit.n_numeric)
        a2.metric("Categorical Columns", audit.n_categorical)
        a3.metric("Missing Cells", f"{audit.missing_cells_pct}%")
        a4.metric("Duplicate Rows", audit.duplicate_rows)

        if auto_flagged:
            st.info(
                "**Auto-flagged columns** (excluded by default in sidebar): "
                + ", ".join(f"`{c}`" for c in auto_flagged)
            )
            if audit.constant_cols:
                st.write(f"- **Constant / Zero-variance:** {', '.join(audit.constant_cols)}")
            if audit.high_missing_cols:
                st.write(
                    "- **High Missingness:** "
                    + ", ".join(f"{c} ({pct}%)" for c, pct in audit.high_missing_cols)
                )
            if audit.id_like_cols:
                st.write(f"- **ID-like / Unique Identifiers:** {', '.join(audit.id_like_cols)}")
        else:
            st.success("No constant, high-missing, or ID-like columns detected.")

        st.markdown("### Data Preview (First 100 Rows)")
        st.dataframe(df.head(100), width="stretch")

    # ==================== TAB 4: VALIDATE & EXPORT ====================
    with tab_export:
        st.subheader("Validate Feature Subset & Export for Model Building")

        preset = st.radio(
            "Quick Selection Preset",
            ["Essential Only", "Essential + Useful", "Top K Features", "Custom"],
            horizontal=True,
        )

        all_ranked = results_df["Feature"].tolist()
        if preset == "Essential Only":
            default_selected = essential_features if essential_features else all_ranked[: max(1, len(all_ranked) // 2)]
        elif preset == "Essential + Useful":
            default_selected = essential_features + useful_features
            if not default_selected:
                default_selected = all_ranked[: max(1, len(all_ranked) // 2)]
        elif preset == "Top K Features":
            k_val = st.slider("Select Top K features", min_value=1, max_value=len(all_ranked), value=min(5, len(all_ranked)))
            default_selected = all_ranked[:k_val]
        else:
            default_selected = essential_features if essential_features else all_ranked[:3]

        selected_features = st.multiselect(
            "Final Selected Input Features",
            options=all_ranked,
            default=default_selected,
        )

        if not selected_features:
            st.warning("Select at least one feature to validate or export.")
            st.stop()

        # Cross-Validation Benchmark
        st.markdown("### Empirical Validation (Cross-Validation Benchmark)")
        if st.button("🚀 Run CV Benchmark: All Features vs Selected Features", type="primary"):
            try:
                with st.spinner("Running cross-validation..."):
                    bench = evaluate_subset_cv(
                        df=df,
                        selected_features=selected_features,
                        target_col=target_col,
                        problem_type=problem_type,
                        excluded_cols=excluded_cols,
                    )
                b1, b2, b3, b4 = st.columns(4)
                b1.metric(
                    f"All Features ({bench['all_features_count']})",
                    f"{bench['all_score']:.4f}",
                    help=f"{bench['cv_folds']}-fold CV {bench['metric_name']}",
                )
                b2.metric(
                    f"Selected Features ({bench['selected_features_count']})",
                    f"{bench['selected_score']:.4f}",
                    delta=f"{bench['delta']:+.4f}",
                    help=f"{bench['cv_folds']}-fold CV {bench['metric_name']}",
                )
                b3.metric("Feature Reduction", f"{bench['reduction_pct']}%")
                b4.metric("Metric", str(bench["metric_name"]))
            except Exception as exc:
                st.error(f"Benchmark failed: {exc}")

        st.markdown("### Export Ready-to-Train Artifacts")
        ex1, ex2 = st.columns(2)

        filtered_df = df[selected_features + [target_col]]
        with ex1:
            st.download_button(
                label="⬇️ Download Filtered Dataset (.csv)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name=f"selected_features_{target_col}.csv",
                mime="text/csv",
                width="stretch",
            )

        with ex2:
            st.download_button(
                label="⬇️ Download Importance Report (.csv)",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name=f"feature_importance_{target_col}.csv",
                mime="text/csv",
                width="stretch",
            )

        st.markdown("### Copyable Python Code for Model Building")
        model_import = (
            "from sklearn.ensemble import RandomForestClassifier as Model"
            if problem_type == "Classification"
            else "from sklearn.ensemble import RandomForestRegressor as Model"
        )
        py_snippet = f"""import pandas as pd
from sklearn.model_selection import train_test_split
{model_import}

SELECTED_FEATURES = {json.dumps(selected_features, indent=4)}
TARGET = {json.dumps(target_col)}

df = pd.read_csv("your_dataset.csv")
X = pd.get_dummies(df[SELECTED_FEATURES], drop_first=True)
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = Model(random_state=42)
model.fit(X_train, y_train)
print("Score:", model.score(X_test, y_test))
"""
        st.code(py_snippet, language="python")


if __name__ == "__main__":
    main()
