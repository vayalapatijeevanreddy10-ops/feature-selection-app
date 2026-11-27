# Input Feature Selection Studio

An interactive Machine Learning tool to identify which input columns in a CSV dataset are truly important for predicting a target variable.

## Features

- **Automatic Problem Detection**: Infers Classification vs Regression from the target column (with manual override).
- **Automated Data Audit**: Flags constant/zero-variance columns, high-missingness columns, and ID-like unique identifiers.
- **Multi-Method Consensus Scoring**: Evaluates features across 5 complementary algorithms:
  1. **Random Forest Importance** (non-linear & interaction-aware)
  2. **Permutation Importance** (validation-split based, unbiased by cardinality)
  3. **Mutual Information** (captures arbitrary non-linear dependencies)
  4. **Statistical F-Test** (ANOVA / F-regression with p-values)
  5. **L1 Regularization** (Lasso / L1 Logistic Regression sparse selection)
- **Correlation & Multicollinearity Detection**: Highlights redundant feature pairs (`|r| >= threshold`) and recommends which one to drop.
- **Live Cross-Validation Benchmark**: Compares model performance using **All Features** vs **Selected Features**.
- **One-Click Exports**: Download a cleaned CSV containing only selected features + target, the full importance report CSV, or a ready-to-run Python training snippet.

## Quick Start

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

## Project Structure

- `app.py` — Interactive Streamlit dashboard
- `feature_selector.py` — Core feature auditing, multi-method scoring, multicollinearity detection, and CV benchmarking engine
- `sample_data.py` — Built-in sample datasets (House Prices, Customer Churn, Breast Cancer, Diabetes)
- `test_feature_selector.py` — Automated verification tests
- `.streamlit/config.toml` — Production Streamlit server configuration
- `Dockerfile` & `.dockerignore` — Container configuration for cloud platforms

## Deployment

### Option 1: Streamlit Community Cloud (Free & Fastest)
1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy**.

### Option 2: Hugging Face Spaces (Free)
1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) and choose **Streamlit** as the SDK.
2. Upload or push `app.py`, `feature_selector.py`, `sample_data.py`, `requirements.txt`, and `.streamlit/config.toml`.

### Option 3: Docker (Render / Railway / Google Cloud Run)
```bash
docker build -t feature-selection-app .
docker run -p 8501:8501 feature-selection-app
```
