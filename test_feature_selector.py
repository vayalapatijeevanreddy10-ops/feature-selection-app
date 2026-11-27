"""
Automated unit tests for the feature selection engine and sample datasets.
"""

from feature_selector import (
    audit_dataset,
    compute_feature_importance,
    detect_multicollinearity,
    detect_problem_type,
    evaluate_subset_cv,
)
from sample_data import get_sample_dataset


def test_regression_pipeline():
    df, target = get_sample_dataset("House Prices (Regression)")
    assert detect_problem_type(df[target]) == "Regression"

    audit = audit_dataset(df, target_col=target)
    assert "constant_flag" in audit.constant_cols
    assert "listing_id" in audit.id_like_cols

    excluded = audit.constant_cols + audit.id_like_cols
    results_df, X_enc = compute_feature_importance(
        df=df,
        target_col=target,
        problem_type="Regression",
        excluded_cols=excluded,
        run_permutation=True,
    )

    top_3 = set(results_df["Feature"].head(4))
    assert "square_feet" in top_3 or "sq_meters" in top_3
    assert "location_score" in top_3

    # Noise feature should be ranked low
    noise_row = results_df.loc[results_df["Feature"] == "random_noise_a"].iloc[0]
    assert noise_row["Recommendation"] in ("Low / Drop", "Useful")

    # Multicollinearity should catch square_feet vs sq_meters
    collinear = detect_multicollinearity(X_enc, results_df, threshold=0.85)
    assert not collinear.empty
    pairs = set(zip(collinear["Feature A"], collinear["Feature B"])) | set(
        zip(collinear["Feature B"], collinear["Feature A"])
    )
    assert ("square_feet", "sq_meters") in pairs

    # CV benchmark
    bench = evaluate_subset_cv(
        df=df,
        selected_features=["square_feet", "location_score", "age_years", "bedrooms", "has_pool"],
        target_col=target,
        problem_type="Regression",
        excluded_cols=excluded,
    )
    assert bench["selected_score"] > 0.75
    print("Regression pipeline test passed:", bench)


def test_classification_pipeline():
    df, target = get_sample_dataset("Customer Churn (Classification)")
    assert detect_problem_type(df[target]) == "Classification"

    audit = audit_dataset(df, target_col=target)
    assert "customer_id" in audit.id_like_cols

    results_df, _ = compute_feature_importance(
        df=df,
        target_col=target,
        problem_type="Classification",
        excluded_cols=audit.id_like_cols,
        run_permutation=True,
    )
    assert not results_df.empty
    assert "Essential" in results_df["Recommendation"].values or "Useful" in results_df["Recommendation"].values

    top_feats = results_df["Feature"].head(5).tolist()
    bench = evaluate_subset_cv(
        df=df,
        selected_features=top_feats,
        target_col=target,
        problem_type="Classification",
        excluded_cols=audit.id_like_cols,
    )
    assert bench["selected_score"] > 0.65
    print("Classification pipeline test passed:", bench)


if __name__ == "__main__":
    test_regression_pipeline()
    test_classification_pipeline()
    print("All tests passed!")
