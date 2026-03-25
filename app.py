from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


st.set_page_config(
    page_title="Model Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATASET_PATH = "task1_dataset.csv"
NUMERIC_IMPUTE_COLUMNS = ["income", "loan_amount", "credit_score", "annual_spend"]
OUTLIER_COLUMNS = ["income", "loan_amount", "credit_score", "annual_spend", "num_transactions"]
CATEGORICAL_COLUMNS = ["city", "employment_type", "loan_type"]
SCALED_COLUMNS = ["income", "loan_amount", "credit_score", "annual_spend", "num_transactions"]


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }

        /* ── Base App ── */
        .stApp {
            background: #0b0e13;
            color: #e8e3d8;
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background: #0f1319;
            border-right: 1px solid #1e2530;
        }
        [data-testid="stSidebar"] * { color: #c8c2b4; }
        [data-testid="stSidebar"] .stSlider > label,
        [data-testid="stSidebar"] .stNumberInput > label,
        [data-testid="stSidebar"] .stSelectbox > label,
        [data-testid="stSidebar"] .stDateInput > label {
            font-family: 'DM Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #6b7585;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: #161c25;
            border-color: #1e2530;
            border-radius: 6px;
        }
        [data-testid="stSidebar"] input {
            background: #161c25 !important;
            border-color: #1e2530 !important;
            color: #e8e3d8 !important;
            border-radius: 6px !important;
        }

        /* ── Tabs ── */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            background: transparent;
            border-bottom: 1px solid #1e2530;
            gap: 0;
            padding: 0;
        }
        div[data-testid="stTabs"] [data-baseweb="tab"] {
            font-family: 'DM Mono', monospace;
            font-size: 0.73rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #4a5568;
            padding: 0.75rem 1.4rem;
            border-radius: 0;
            border-bottom: 2px solid transparent;
            background: transparent;
            transition: all 0.18s ease;
        }
        div[data-testid="stTabs"] [data-baseweb="tab"]:hover {
            color: #a89d8a;
            background: rgba(255,255,255,0.02);
        }
        div[data-testid="stTabs"] [aria-selected="true"] {
            color: #d4b896;
            border-bottom-color: #d4b896;
            background: transparent;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
            background: transparent;
        }

        /* ── Buttons ── */
        div[data-testid="stButton"] > button {
            font-family: 'DM Mono', monospace;
            font-size: 0.75rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            background: transparent;
            border: 1px solid #d4b896;
            color: #d4b896;
            border-radius: 4px;
            padding: 0.65rem 1.8rem;
            transition: all 0.2s ease;
        }
        div[data-testid="stButton"] > button:hover {
            background: #d4b896;
            color: #0b0e13;
        }

        /* ── Dataframe ── */
        [data-testid="stDataFrame"] {
            border: 1px solid #1e2530;
            border-radius: 8px;
            overflow: hidden;
        }

        /* ── Expander ── */
        [data-testid="stExpander"] {
            border: 1px solid #1e2530 !important;
            border-radius: 8px !important;
            background: #0f1319;
        }
        [data-testid="stExpander"] summary {
            font-family: 'DM Mono', monospace;
            font-size: 0.73rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #6b7585;
        }

        /* ── Info / alerts ── */
        [data-testid="stAlert"] {
            background: #0f1319;
            border: 1px solid #1e2530;
            border-radius: 8px;
            color: #7a8fa8;
            font-family: 'DM Mono', monospace;
            font-size: 0.78rem;
        }

        /* ── Custom components ── */
        .page-header {
            padding: 2.4rem 0 1.2rem;
            border-bottom: 1px solid #1e2530;
            margin-bottom: 2rem;
        }
        .page-eyebrow {
            font-family: 'DM Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #d4b896;
            margin-bottom: 0.6rem;
        }
        .page-title {
            font-family: 'Syne', sans-serif;
            font-size: 2.8rem;
            font-weight: 800;
            line-height: 1;
            letter-spacing: -0.03em;
            color: #f0ebe0;
            margin: 0;
        }
        .page-subtitle {
            font-size: 0.92rem;
            color: #4a5568;
            margin-top: 0.5rem;
            font-weight: 300;
        }

        .kpi-row {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1px;
            background: #1e2530;
            border: 1px solid #1e2530;
            border-radius: 10px;
            overflow: hidden;
            margin-bottom: 2rem;
        }
        .kpi-cell {
            background: #0f1319;
            padding: 1.4rem 1.6rem;
        }
        .kpi-label {
            font-family: 'DM Mono', monospace;
            font-size: 0.68rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #4a5568;
            margin-bottom: 0.5rem;
        }
        .kpi-value {
            font-family: 'Syne', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            color: #f0ebe0;
            line-height: 1;
        }
        .kpi-delta {
            font-family: 'DM Mono', monospace;
            font-size: 0.7rem;
            color: #6b7585;
            margin-top: 0.35rem;
        }

        .section-label {
            font-family: 'DM Mono', monospace;
            font-size: 0.68rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #4a5568;
            border-bottom: 1px solid #1e2530;
            padding-bottom: 0.5rem;
            margin-bottom: 1rem;
        }

        .predict-panel {
            background: #0f1319;
            border: 1px solid #1e2530;
            border-radius: 10px;
            padding: 2rem;
        }
        .predict-result {
            background: #161c25;
            border: 1px solid #1e2530;
            border-radius: 8px;
            padding: 1.6rem;
            margin-top: 1.4rem;
        }
        .predict-label {
            font-family: 'DM Mono', monospace;
            font-size: 0.68rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #4a5568;
            margin-bottom: 0.5rem;
        }
        .predict-value {
            font-family: 'Syne', sans-serif;
            font-size: 3.2rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            color: #d4b896;
            line-height: 1;
        }
        .predict-note {
            font-family: 'DM Mono', monospace;
            font-size: 0.72rem;
            color: #4a5568;
            margin-top: 0.6rem;
        }

        .model-badge {
            display: inline-block;
            font-family: 'DM Mono', monospace;
            font-size: 0.65rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.25rem 0.65rem;
            border-radius: 3px;
            background: rgba(212,184,150,0.1);
            color: #d4b896;
            border: 1px solid rgba(212,184,150,0.2);
            margin-bottom: 1rem;
        }

        .param-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1px;
            background: #1e2530;
            border: 1px solid #1e2530;
            border-radius: 8px;
            overflow: hidden;
        }
        .param-cell {
            background: #0f1319;
            padding: 0.9rem 1.1rem;
        }
        .param-key {
            font-family: 'DM Mono', monospace;
            font-size: 0.65rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #4a5568;
        }
        .param-val {
            font-family: 'DM Mono', monospace;
            font-size: 0.9rem;
            color: #d4b896;
            margin-top: 0.2rem;
        }

        .sidebar-logo {
            font-family: 'Syne', sans-serif;
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #f0ebe0;
            padding: 0.5rem 0 1.4rem;
            border-bottom: 1px solid #1e2530;
            margin-bottom: 1.4rem;
        }
        .sidebar-logo span {
            color: #d4b896;
        }
        .sidebar-section {
            font-family: 'DM Mono', monospace;
            font-size: 0.62rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #4a5568;
            padding: 0.8rem 0 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_data(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


def cap_series_with_bounds(series: pd.Series, lower_bound: float, upper_bound: float) -> pd.Series:
    return pd.Series(np.clip(series, lower_bound, upper_bound), index=series.index)


def prepare_training_data(df: pd.DataFrame):
    cleaned_df = df.copy()

    medians: dict[str, float] = {}
    for column in NUMERIC_IMPUTE_COLUMNS:
        median_value = float(cleaned_df[column].median())
        cleaned_df[column] = cleaned_df[column].fillna(median_value)
        medians[column] = median_value

    outlier_bounds: dict[str, tuple[float, float]] = {}
    for column in OUTLIER_COLUMNS:
        q1 = cleaned_df[column].quantile(0.25)
        q3 = cleaned_df[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = float(q1 - 1.5 * iqr)
        upper_bound = float(q3 + 1.5 * iqr)
        cleaned_df[column] = cap_series_with_bounds(cleaned_df[column], lower_bound, upper_bound)
        outlier_bounds[column] = (lower_bound, upper_bound)

    y = cleaned_df["target"].copy()
    X = cleaned_df.drop(columns=["target"]).copy()

    X["date"] = pd.to_datetime(X["date"], errors="coerce")
    X["year"] = X["date"].dt.year
    X["month"] = X["date"].dt.month
    X["day"] = X["date"].dt.day
    X["dayofweek"] = X["date"].dt.dayofweek
    X = X.drop(columns=["date"])

    for column in CATEGORICAL_COLUMNS:
        X[column] = X[column].astype(str)

    X = pd.get_dummies(X, columns=CATEGORICAL_COLUMNS, drop_first=True, dtype=int)

    fill_values = X.median(numeric_only=True).to_dict()
    X = X.fillna(fill_values)

    scaler = StandardScaler()
    X[SCALED_COLUMNS] = scaler.fit_transform(X[SCALED_COLUMNS])

    metadata = {
        "medians": medians,
        "outlier_bounds": outlier_bounds,
        "fill_values": fill_values,
        "model_columns": X.columns.tolist(),
        "scaler": scaler,
        "categorical_options": {
            column: sorted(cleaned_df[column].dropna().astype(str).unique().tolist())
            for column in CATEGORICAL_COLUMNS
        },
        "numeric_defaults": {
            column: float(cleaned_df[column].median())
            for column in ["age", "income", "loan_amount", "credit_score", "num_transactions", "annual_spend"]
        },
        "date_default": str(pd.to_datetime(df["date"], errors="coerce").dropna().median().date()),
    }
    return X, y, metadata


@st.cache_resource(show_spinner=False)
def train_notebook_model(file_path: str):
    df = load_data(file_path)
    X, y, metadata = prepare_training_data(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    param_dist = {
        "n_estimators": [200, 300, 500, 700],
        "max_depth": [None, 10, 20, 30, 40],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    }

    rf_search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_distributions=param_dist,
        n_iter=20,
        cv=5,
        scoring="r2",
        random_state=42,
        n_jobs=1,
    )
    rf_search.fit(X_train, y_train)
    model = rf_search.best_estimator_
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    comparison_models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "Lasso": Lasso(alpha=0.001, random_state=42),
        "Elastic Net": ElasticNet(alpha=0.001, l1_ratio=0.5, random_state=42),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=300, min_samples_split=5, min_samples_leaf=4, max_features=None),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "Extra Trees": ExtraTreesRegressor(random_state=42, n_estimators=300),
        "AdaBoost": AdaBoostRegressor(random_state=42),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "SVR": SVR(),
    }

    comparison_results = []
    for name, estimator in comparison_models.items():
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        comparison_results.append({
            "Model": name,
            "R²": round(r2_score(y_test, y_pred), 4),
            "MSE": round(mean_squared_error(y_test, y_pred), 2),
        })

    comparison_df = (
        pd.DataFrame(comparison_results)
        .sort_values(by="R²", ascending=False)
        .reset_index(drop=True)
    )
    comparison_df.index = comparison_df.index + 1

    return {
        "raw_df": df,
        "features": X,
        "model": model,
        "best_params": rf_search.best_params_,
        "mse": mse,
        "r2": r2,
        "comparison_df": comparison_df,
        "metadata": metadata,
        "X_train_size": len(X_train),
        "X_test_size": len(X_test),
        "n_features": X.shape[1],
    }


def build_prediction_frame(inputs: dict[str, object], metadata: dict[str, object]) -> pd.DataFrame:
    row = pd.DataFrame([inputs]).copy()
    for column, median_value in metadata["medians"].items():
        row[column] = row[column].fillna(median_value)
    for column, bounds in metadata["outlier_bounds"].items():
        lower_bound, upper_bound = bounds
        row[column] = cap_series_with_bounds(row[column].astype(float), lower_bound, upper_bound)
    row["date"] = pd.to_datetime(row["date"], errors="coerce")
    row["year"] = row["date"].dt.year
    row["month"] = row["date"].dt.month
    row["day"] = row["date"].dt.day
    row["dayofweek"] = row["date"].dt.dayofweek
    row = row.drop(columns=["date"])
    for column in CATEGORICAL_COLUMNS:
        row[column] = row[column].astype(str)
    row = pd.get_dummies(row, columns=CATEGORICAL_COLUMNS, drop_first=True, dtype=int)
    row = row.reindex(columns=metadata["model_columns"], fill_value=0)
    row = row.fillna(metadata["fill_values"])
    scaler: StandardScaler = metadata["scaler"]
    row[SCALED_COLUMNS] = scaler.transform(row[SCALED_COLUMNS])
    return row


def build_sidebar_inputs(metadata: dict[str, object], results: dict) -> dict[str, object]:
    st.sidebar.markdown('<div class="sidebar-logo">Model<span>◈</span>Studio</div>', unsafe_allow_html=True)

    raw_df = results["raw_df"]
    numeric_defaults = metadata["numeric_defaults"]
    categorical_options = metadata["categorical_options"]

    st.sidebar.markdown('<div class="sidebar-section">Date & Demographics</div>', unsafe_allow_html=True)
    date_val = st.sidebar.date_input("Date", value=pd.to_datetime(metadata["date_default"]).date())
    age_val = st.sidebar.slider("Age", min_value=int(raw_df["age"].min()), max_value=int(raw_df["age"].max()), value=int(numeric_defaults["age"]))

    st.sidebar.markdown('<div class="sidebar-section">Financial Profile</div>', unsafe_allow_html=True)
    income_val = st.sidebar.number_input("Income", min_value=0.0, value=float(numeric_defaults["income"]), step=1000.0)
    loan_amount_val = st.sidebar.number_input("Loan Amount", min_value=0.0, value=float(numeric_defaults["loan_amount"]), step=5000.0)
    credit_score_val = st.sidebar.number_input("Credit Score", min_value=0.0, value=float(numeric_defaults["credit_score"]), step=1.0)
    annual_spend_val = st.sidebar.number_input("Annual Spend", min_value=0.0, value=float(numeric_defaults["annual_spend"]), step=5000.0)
    num_tx_val = st.sidebar.slider("Transactions", min_value=int(raw_df["num_transactions"].min()), max_value=int(raw_df["num_transactions"].max()), value=int(numeric_defaults["num_transactions"]))

    st.sidebar.markdown('<div class="sidebar-section">Classification</div>', unsafe_allow_html=True)
    city_val = st.sidebar.selectbox("City", options=categorical_options["city"])
    employment_val = st.sidebar.selectbox("Employment Type", options=categorical_options["employment_type"])
    loan_type_val = st.sidebar.selectbox("Loan Type", options=categorical_options["loan_type"])

    return {
        "date": date_val,
        "age": age_val,
        "income": income_val,
        "loan_amount": loan_amount_val,
        "credit_score": credit_score_val,
        "num_transactions": num_tx_val,
        "annual_spend": annual_spend_val,
        "city": city_val,
        "employment_type": employment_val,
        "loan_type": loan_type_val,
    }


def render_kpi_row(results: dict) -> None:
    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi-cell">
                <div class="kpi-label">Dataset rows</div>
                <div class="kpi-value">{len(results["raw_df"]):,}</div>
                <div class="kpi-delta">{results["n_features"]} engineered features</div>
            </div>
            <div class="kpi-cell">
                <div class="kpi-label">Model R²</div>
                <div class="kpi-value">{results["r2"]:.4f}</div>
                <div class="kpi-delta">Tuned Random Forest · CV=5</div>
            </div>
            <div class="kpi-cell">
                <div class="kpi-label">Test MSE</div>
                <div class="kpi-value">{results["mse"]:,.0f}</div>
                <div class="kpi-delta">{results["X_test_size"]:,} test samples · 80/20 split</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_params(best_params: dict) -> None:
    cells = "".join(
        f'<div class="param-cell"><div class="param-key">{k}</div><div class="param-val">{v}</div></div>'
        for k, v in best_params.items()
    )
    st.markdown(
        f'<div class="model-badge">Best hyperparameters · RandomizedSearchCV</div>'
        f'<div class="param-grid">{cells}</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()

    with st.spinner("Training model…"):
        try:
            results = train_notebook_model(DATASET_PATH)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            st.stop()

    inputs = build_sidebar_inputs(results["metadata"], results)

    # ── Header ──────────────────────────────────────────────
    st.markdown(
        """
        <div class="page-header">
            <div class="page-eyebrow">Regression · Random Forest</div>
            <div class="page-title">Model Studio</div>
            <div class="page-subtitle">Tuned pipeline from task-1.ipynb — preprocessing, training, and live inference</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_row(results)

    # ── Tabs ─────────────────────────────────────────────────
    tab_data, tab_predict, tab_compare, tab_params = st.tabs(
        ["Dataset", "Predict", "Benchmarks", "Parameters"]
    )

    # ── Dataset tab ──────────────────────────────────────────
    with tab_data:
        st.markdown('<div class="section-label">Raw data · first 20 rows</div>', unsafe_allow_html=True)
        st.dataframe(
            results["raw_df"].head(20),
            use_container_width=True,
            height=360,
        )



    # ── Predict tab ───────────────────────────────────────────
    with tab_predict:
        st.markdown('<div class="predict-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Live inference · adjust controls in sidebar</div>', unsafe_allow_html=True)

        run = st.button("Run Prediction →", type="primary")

        if run:
            pred_frame = build_prediction_frame(inputs, results["metadata"])
            prediction = float(results["model"].predict(pred_frame)[0])
            st.markdown(
                f"""
                <div class="predict-result">
                    <div class="predict-label">Predicted target value</div>
                    <div class="predict-value">{prediction:,.2f}</div>
                    <div class="predict-note">Tuned Random Forest · {results["n_features"]} features</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("Prediction payload"):
                st.dataframe(pd.DataFrame([inputs]), use_container_width=True)
        else:
            st.markdown(
                '<p style="font-family:\'DM Mono\',monospace;font-size:0.78rem;color:#4a5568;margin-top:1rem;">'
                'Configure inputs in the sidebar, then click Run Prediction.</p>',
                unsafe_allow_html=True,
            )

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Benchmarks tab ────────────────────────────────────────
    with tab_compare:
        st.markdown('<div class="section-label">Model comparison · sorted by R²</div>', unsafe_allow_html=True)

        comparison_view = results["comparison_df"].copy()
        comparison_view["R²"] = comparison_view["R²"].map(lambda value: f"{value:.4f}")
        comparison_view["MSE"] = comparison_view["MSE"].map(lambda value: f"{value:,.2f}")
        st.dataframe(comparison_view, use_container_width=True, height=420)

        best_model = results["comparison_df"].iloc[0]["Model"]
        best_r2 = results["comparison_df"].iloc[0]["R²"]
        st.markdown(
            f'<p style="font-family:\'DM Mono\',monospace;font-size:0.72rem;color:#4a5568;margin-top:0.8rem;">'
            f'Top performer: <span style="color:#d4b896">{best_model}</span> at R² = {best_r2:.4f}</p>',
            unsafe_allow_html=True,
        )

    # ── Parameters tab ────────────────────────────────────────
    with tab_params:
        st.markdown('<div class="section-label">Hyperparameter search results</div>', unsafe_allow_html=True)
        render_params(results["best_params"])

        st.markdown('<div class="section-label" style="margin-top:1.8rem;">Full comparison table</div>', unsafe_allow_html=True)
        st.dataframe(results["comparison_df"], use_container_width=True, height=420)


if __name__ == "__main__":
    main()
