"""Tabular Preprocessing Console — interactive EDA for Crop Recommendation.
Real-time parameter changes with before/after comparison.
"""
from pathlib import Path
import sys

import streamlit as st
import pandas as pd
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
TAB_DIR = ROOT / "tabular_analysis"
CSV_PATH = TAB_DIR / "data" / "Crop_recommendation.csv"

st.set_page_config(page_title="Tabular Console", layout="wide")

# ── helpers ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_raw():
    return pd.read_csv(CSV_PATH)

def encode_target(s):
    return s.astype("category").cat.codes

def apply_pipeline(df, target, scaler, outliers, test_size, drop_cols):
    """Return (train, test, metrics_dict) applying chosen transformations."""
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    from sklearn.model_selection import train_test_split

    work = df.drop(columns=[c for c in drop_cols if c in df.columns and c != target], errors="ignore")
    num = work.select_dtypes(include=[np.number]).columns.tolist()
    if target in num:
        num.remove(target)
    cat = [c for c in work.columns if c not in num and c != target]

    X = work.drop(columns=[target])
    y = encode_target(work[target]) if work[target].dtype == object else work[target]

    # scaling
    if scaler != "none":
        sc = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}[scaler]
        scm = sc()
        X[num] = scm.fit_transform(X[num])

    # outlier removal on original scale
    n_before = len(X)
    if outliers != "none":
        if outliers == "iqr":
            Q1, Q3 = X[num].quantile(0.25), X[num].quantile(0.75)
            mask = ~((X[num] < (Q1 - 1.5 * (Q3 - Q1))) | (X[num] > (Q3 + 1.5 * (Q3 - Q1)))).any(axis=1)
        else:
            from scipy.stats import zscore
            mask = (np.abs(zscore(X[num])) < 3).all(axis=1)
        X, y = X[mask], y[mask]
    n_after = len(X)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
    metrics = {
        "rows_before": n_before, "rows_after": n_after,
        "removed": n_before - n_after, "pct_removed": round(100 * (n_before - n_after) / max(n_before, 1), 1),
        "n_features": X.shape[1], "n_train": len(X_tr), "n_test": len(X_te),
        "scaler": scaler, "outliers": outliers, "test_size": test_size,
        "drop_cols": drop_cols, "target": target,
    }
    return X_tr, X_te, y_tr, y_te, metrics, X, y


# ── sidebar: parameters ─────────────────────────────────────────────────────
st.sidebar.title("Pipeline Parameters")
st.sidebar.markdown("**DATA**")
file_path = st.sidebar.text_input("File path", str(CSV_PATH))
drop_cols = st.sidebar.multiselect("Drop columns", ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])

st.sidebar.markdown("**PREPROCESSING**")
scaler = st.sidebar.selectbox("Scaler", ["standard", "minmax", "robust", "none"])
outliers = st.sidebar.radio("Outliers", ["none", "iqr", "zscore"])
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.2, 0.05)

# ── load ─────────────────────────────────────────────────────────────────────
raw = load_raw()
target = "label"

st.title("Tabular Preprocessing Console")
st.caption("Crop Recommendation Dataset — DVC-tracked preprocessing")

tab = st.radio("View", ["Overview", "Pipeline", "Analysis"], horizontal=True)

if tab == "Overview":
    st.subheader("About this dataset")
    st.markdown("""
    **Crop Recommendation Dataset** (Kaggle: atharvaingle, Apache 2.0)

    **Purpose:** Help farmers and agricultural advisors decide which crop to
    plant on a given field by learning the soil-nutrient and climate conditions
    under which each crop thrives. The dataset was built by augmenting publicly
    available Indian rainfall, climate and fertilizer records into a clean
    tabular form.

    **Why it matters:** Choosing the wrong crop for a soil type or season leads
    to low yields, wasted fertilizer and financial loss — especially for
    smallholder farmers. A data-driven recommendation turns 7 simple field
    measurements into an actionable planting decision, and serves as a classic
    multi-class classification benchmark (22 crops).

    **Source:** Kaggle — `atharvaingle/crop-recommendation-dataset`
    (built from Indian rainfall / climate / fertilizer data).
    """)

    st.subheader("Feature meanings")
    st.markdown("""
    | Feature | Meaning | Unit | Role |
    |---|---|---|---|
    | **N** | Nitrogen content in soil | mg/kg | Nutrient — leaf/stem growth |
    | **P** | Phosphorus content in soil | mg/kg | Nutrient — root/flower development |
    | **K** | Potassium content in soil | mg/kg | Nutrient — disease resistance, water regulation |
    | **temperature** | Average air temperature | °C | Climate — growing-season warmth |
    | **humidity** | Average relative humidity | % | Climate — moisture availability |
    | **ph** | Soil pH (acidity/alkalinity) | pH scale | Soil — nutrient uptake range |
    | **rainfall** | Total rainfall | mm | Climate — water supply |
    | **label** | Recommended crop | 22 classes | **Target** — what to predict |

    **How to read a row:** `N=90, P=42, K=43, temp=20.9°C, humidity=82%, pH=6.5,
    rainfall=203mm → rice`. Each row is one field observation; the model learns
    the nutrient+climate signature of each crop.
    """)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(raw))
    c2.metric("Columns", len(raw.columns))
    c3.metric("Missing cells", int(raw.isnull().sum().sum()))
    c4.metric("Target classes", raw[target].nunique())

    st.subheader("Data preview")
    st.dataframe(raw.head(20), use_container_width=True)

    st.subheader("Column info")
    info = pd.DataFrame({"dtype": raw.astype(str).dtypes,
                         "nulls": raw.isnull().sum(),
                         "unique": raw.nunique()})
    st.table(info)

elif tab == "Pipeline":
    # ── run pipeline with current params ─────────────────────────────────────
    try:
        X_tr, X_te, y_tr, y_te, m, X_full, y_full = apply_pipeline(
            raw, target, scaler, outliers, test_size, drop_cols)
    except Exception as e:
        st.error(f"Pipeline error: {e}")
        st.stop()

    st.subheader("Run Pipeline")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows before", m["rows_before"])
    c2.metric("Rows after", m["rows_after"])
    c3.metric("Removed", f"{m['removed']} ({m['pct_removed']}%)")
    c4.metric("Features", m["n_features"])

    # YAML preview
    cfg = {
        "data": {"raw": "data/raw/dataset.csv", "path": file_path},
        "preprocessing": {
            "numeric": {"strategy": "median", "scaler": scaler},
            "encoding": {"strategy": "onehot", "target": target},
            "drop_first": True, "drop_cols": drop_cols,
        },
        "outliers": {"method": outliers},
        "split": {"test_size": test_size, "random_state": 42},
    }
    st.code(yaml.safe_dump(cfg, sort_keys=False), language="yaml")

    # train/test info
    st.markdown(f"**Split:** {m['n_train']} train / {m['n_test']} test rows")
    st.caption(f"Scaler: `{m['scaler']}` | Outliers: `{m['outliers']}` | "
               f"Dropped: {m['drop_cols'] or 'none'} | Target: `{m['target']}`")

    # ── Before vs After ─────────────────────────────────────────────────────
    st.subheader("Before vs After")
    col_raw, col_proc = st.columns(2)
    with col_raw:
        st.markdown("**Raw features**")
        st.dataframe(raw.drop(columns=[target]).head(10), use_container_width=True)
        st.caption(f"Shape: {raw.shape} | dtypes: {raw.dtypes.value_counts().to_dict()}")
    with col_proc:
        st.markdown("**Processed features**")
        proc_df = pd.concat([X_full.head(10).reset_index(drop=True),
                             pd.DataFrame({target: y_full.head(10).values})], axis=1)
        st.dataframe(proc_df, use_container_width=True)
        st.caption(f"Shape: {X_full.shape} | scaled: {scaler} | outliers: {outliers}")

    # download processed
    out = pd.concat([X_full, pd.Series(y_full, name=target)], axis=1)
    csv = out.to_csv(index=False)
    st.download_button("Download processed CSV", csv, "data_processed.csv", "text/csv")

else:  # Analysis
    st.subheader("Distribution")
    feat = st.selectbox("Feature", ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3))
    raw[feat].hist(bins=30, ax=ax, color="steelblue", edgecolor="white")
    ax.set_title(f"{feat} distribution")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Class balance")
    vc = raw[target].value_counts()
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(vc.index, vc.values, color="coral")
    ax.set_title("Samples per crop")
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation heatmap")
    num_cols = raw.select_dtypes(include=[np.number]).columns.tolist()
    corr = raw[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num_cols)), num_cols, rotation=45, ha="right")
    ax.set_yticks(range(len(num_cols)), num_cols)
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature vs Target (ANOVA)")
    from scipy import stats
    rows = []
    for col in num_cols:
        groups = [g[col].values for _, g in raw.groupby(target)]
        f, p = stats.f_oneway(*groups)
        rows.append({"feature": col, "F": round(f, 1), "p": f"{p:.2e}"})
    anova = pd.DataFrame(rows).sort_values("F", ascending=False)
    st.table(anova)
    st.caption("Higher F = more discriminative for crop classification")
