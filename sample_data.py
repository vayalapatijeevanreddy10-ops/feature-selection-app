"""
Built-in sample datasets for instant exploration and testing of feature selection.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes


def get_sample_dataset(name: str) -> tuple[pd.DataFrame, str]:
    """Return (dataframe, default_target_column) for a named sample dataset."""
    rng = np.random.default_rng(42)

    if name == "House Prices (Regression)":
        n = 500
        sqft = rng.normal(1850, 550, n).clip(500, 5000)
        bedrooms = np.round(sqft / 520 + rng.normal(0, 0.5, n)).clip(1, 7).astype(int)
        location_score = rng.uniform(1, 10, n)
        age_years = rng.integers(0, 60, n)
        has_pool = rng.choice(["Yes", "No"], size=n, p=[0.22, 0.78])

        # Redundant collinear feature (square meters ~= sqft * 0.0929)
        sq_meters = sqft * 0.0929 + rng.normal(0, 1.5, n)

        # Noise / ID features that should be ranked Low / Drop
        listing_id = [f"MLS-{10000 + i}" for i in range(n)]
        random_noise_a = rng.normal(0, 1, n)
        random_noise_b = rng.choice(["Alpha", "Beta", "Gamma", "Delta"], size=n)
        constant_flag = np.ones(n, dtype=int)

        pool_bonus = np.where(np.array(has_pool) == "Yes", 35000, 0)
        price = (
            65000
            + 185 * sqft
            + 18000 * location_score
            - 1100 * age_years
            + 8000 * bedrooms
            + pool_bonus
            + rng.normal(0, 18000, n)
        )

        df = pd.DataFrame(
            {
                "listing_id": listing_id,
                "square_feet": np.round(sqft, 1),
                "sq_meters": np.round(sq_meters, 2),
                "bedrooms": bedrooms,
                "location_score": np.round(location_score, 2),
                "age_years": age_years,
                "has_pool": has_pool,
                "random_noise_a": np.round(random_noise_a, 3),
                "random_noise_b": random_noise_b,
                "constant_flag": constant_flag,
                "house_price": np.round(price, 0),
            }
        )
        return df, "house_price"

    if name == "Customer Churn (Classification)":
        n = 600
        tenure_months = rng.integers(1, 72, n)
        monthly_charges = rng.uniform(20, 120, n)
        contract_type = rng.choice(["Month-to-Month", "One Year", "Two Year"], size=n, p=[0.55, 0.25, 0.20])
        support_tickets = rng.poisson(1.8, n)
        payment_delay_days = rng.exponential(4.0, n).round(1)

        # Redundant feature
        annual_spend_est = monthly_charges * 12 + rng.normal(0, 15, n)

        # Irrelevant / ID features
        customer_id = [f"CUST-{50000 + i}" for i in range(n)]
        lucky_digit = rng.integers(0, 10, n)

        contract_risk = np.where(
            np.array(contract_type) == "Month-to-Month",
            1.4,
            np.where(np.array(contract_type) == "One Year", 0.2, -0.8),
        )
        logit = (
            -1.2
            - 0.045 * tenure_months
            + 0.025 * monthly_charges
            + 0.45 * support_tickets
            + 0.12 * payment_delay_days
            + contract_risk
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        churn = np.where(rng.uniform(0, 1, n) < prob, "Yes", "No")

        df = pd.DataFrame(
            {
                "customer_id": customer_id,
                "tenure_months": tenure_months,
                "monthly_charges": np.round(monthly_charges, 2),
                "annual_spend_est": np.round(annual_spend_est, 2),
                "contract_type": contract_type,
                "support_tickets": support_tickets,
                "payment_delay_days": payment_delay_days,
                "lucky_digit": lucky_digit,
                "churn": churn,
            }
        )
        return df, "churn"

    if name == "Breast Cancer (Classification)":
        data = load_breast_cancer(as_frame=True)
        df = data.frame.copy()
        return df, "target"

    if name == "Diabetes Progression (Regression)":
        data = load_diabetes(as_frame=True)
        df = data.frame.copy()
        return df, "target"

    raise ValueError(f"Unknown sample dataset: {name}")
