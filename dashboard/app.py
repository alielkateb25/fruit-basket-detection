"""Fresh Fruit MLOps — unified dashboard.
Detection (YOLO basket) + Tabular (Crop Recommendation) in one app.
Run: .venv/bin/python -m streamlit run dashboard/app.py
"""
import json
from pathlib import Path
import sys
from collections import Counter
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
RAW = ROOT / "data" / "raw"
CSV_PATH = ROOT / "tabular_analysis" / "data" / "Crop_recommendation.csv"

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Fresh Fruit MLOps",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a clean, modern look
st.markdown("""
<style>
/* Hide Streamlit default menu & header for a cleaner app look */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Section cards */
.card {
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 4px rgba(0,0,0,0.04);
}
.card h3, .card h4 {
    margin-top: 0;
    color: #1f2937;
}

/* Metric card tweaks */
[data-testid="stMetricValue"] {
    font-size: 1.75rem;
    font-weight: 700;
}
[data-testid="stMetricLabel"] {
    font-size: 0.9rem;
    color: #6b7280;
}

/* Section headers */
.section-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #111827;
    margin: 1rem 0 0.5rem 0;
}
.section-sub {
    color: #6b7280;
    margin-bottom: 1rem;
}

/* Buttons */
.stButton button {
    border-radius: 8px;
    font-weight: 600;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.5rem 1rem;
    border-radius: 8px 8px 0 0;
}

/* Dataframe */
.stDataFrame {
    border: 1px solid #e5e7eb;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS — DETECTION
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def det_names():
    cfg = yaml.safe_load((RAW / "data.yaml").read_text())
    names = cfg.get("names", [])
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)

@st.cache_data
def det_stats():
    out = {}
    for split in ("train", "valid", "test"):
        imgdir, lbldir = RAW / split / "images", RAW / split / "labels"
        if not imgdir.exists():
            continue
        cnt, n_img, empty = Counter(), 0, 0
        for img in imgdir.iterdir():
            if not img.is_file():
                continue
            n_img += 1
            lab = lbldir / (img.stem + ".txt")
            if not lab.exists() or not lab.stat().st_size:
                empty += 1
                continue
            for line in lab.read_text().splitlines():
                cnt[int(line.split()[0])] += 1
        out[split] = {"images": n_img, "boxes": sum(cnt.values()),
                      "empty": empty, "per_class": dict(cnt)}
    return out

@st.cache_resource
def det_model():
    from ultralytics import YOLO
    w = ROOT / "runs/detect/train/weights/best.pt"
    path = str(w) if w.exists() else "yolov8n.pt"
    return YOLO(path), path

def draw_boxes(img, boxes, names):
    d = ImageDraw.Draw(img)
    for cls_id, conf, xyxy in boxes:
        x0, y0, x1, y1 = xyxy
        d.rectangle([x0, y0, x1, y1], outline="red", width=3)
        d.text((x0 + 2, y0 + 2), f"{names[cls_id]} {conf:.2f}", fill="red")
    return img

@st.cache_data
def box_centers(split, _names):
    rows = []
    imgdir, lbldir = RAW / split / "images", RAW / split / "labels"
    for img in imgdir.iterdir():
        if not img.is_file():
            continue
        lab = lbldir / (img.stem + ".txt")
        if not lab.exists():
            continue
        for line in lab.read_text().splitlines():
            p = line.split()
            c, cx, cy = int(p[0]), float(p[1]), float(p[2])
            kind = "rotten" if "rotten" in _names[c].lower() else "fresh"
            rows.append({"cx": cx, "cy": cy, "class": kind})
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS — TABULAR
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def tab_raw():
    return pd.read_csv(CSV_PATH)

def encode_target(s):
    return s.astype("category").cat.codes

def apply_pipeline(df, target, scaler, outliers, test_size, drop_cols):
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    from sklearn.model_selection import train_test_split
    work = df.drop(columns=[c for c in drop_cols if c in df.columns and c != target], errors="ignore")
    num = work.select_dtypes(include=[np.number]).columns.tolist()
    if target in num:
        num.remove(target)
    X = work.drop(columns=[target])
    y = encode_target(work[target]) if work[target].dtype == object else work[target]
    if scaler != "none":
        sc = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}[scaler]
        X[num] = sc().fit_transform(X[num])
    n_before = len(X)
    if outliers != "none":
        if outliers == "iqr":
            Q1, Q3 = X[num].quantile(0.25), X[num].quantile(0.75)
            mask = ~((X[num] < (Q1 - 1.5 * (Q3 - Q1))) | (X[num] > (Q3 + 1.5 * (Q3 - Q1)))).any(axis=1)
        else:
            from scipy.stats import zscore
            mask = (np.abs(zscore(X[num])) < 3).all(axis=1)
        X, y = X[mask], y[mask]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
    m = {"rows_before": n_before, "rows_after": len(X),
         "removed": n_before - len(X), "pct_removed": round(100 * (n_before - len(X)) / max(n_before, 1), 1),
         "n_features": X.shape[1], "n_train": len(X_tr), "n_test": len(X_te),
         "scaler": scaler, "outliers": outliers, "test_size": test_size,
         "drop_cols": drop_cols, "target": target}
    return X_tr, X_te, y_tr, y_te, m, X, y

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.title("🍎 Fresh Fruit MLOps")
st.sidebar.markdown("---")
section = st.sidebar.radio("Section", ["🔍 Detection (YOLO)", "📊 Tabular (Crop)"])
st.sidebar.markdown("---")
st.sidebar.caption("MLOps pipeline: Data → Training → Validation → Deployment")

# ══════════════════════════════════════════════════════════════════════════════
# DETECTION SECTION
# ══════════════════════════════════════════════════════════════════════════════
if section.startswith("🔍"):
    st.title("🍎 Fruit Basket Detection — YOLO")
    st.caption("Detect fruit type + freshness in a basket photo → REMOVE_ROTTEN / OK")
    page = st.sidebar.radio("Page", ["Overview", "EDA explorer", "Basket detector", "Versions", "Config & targets"])
    names, stats = det_names(), det_stats()

    # ─── Overview ───
    if page == "Overview":
        st.markdown("Detect **fruit type + freshness** in a basket photo. "
                    "`photo → boxes → REMOVE_ROTTEN / OK`")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images", sum(s["images"] for s in stats.values()))
        c2.metric("Boxes", sum(s["boxes"] for s in stats.values()))
        c3.metric("Classes", len(names))
        fresh_n = sum(v for k, v in stats['train']['per_class'].items()
                      if 'fresh' in names[k].lower() and 'rotten' not in names[k].lower())
        rotten_n = sum(v for k, v in stats['train']['per_class'].items()
                       if 'rotten' in names[k].lower())
        c4.metric("Fresh:rotten (train)", f"{fresh_n}:{rotten_n}")

        st.subheader("Classes")
        class_rows = [{"#": i, "Class": n,
                       "Train boxes": stats.get("train", {}).get("per_class", {}).get(i, 0)}
                      for i, n in enumerate(names)]
        st.dataframe(pd.DataFrame(class_rows), width="stretch", hide_index=True)

    # ─── EDA explorer ───
    elif page == "EDA explorer":
        split = st.selectbox("Split", [s for s in ("train", "valid", "test") if s in stats])
        per = stats[split]["per_class"]
        norm = {k: names[k].lower().replace(" ", "") for k in per}
        fruits = sorted({s[5:] if s.startswith("fresh") else s[6:] for s in norm.values()})
        fv = [next((v for k, v in per.items() if norm[k] == f"fresh{f}"), 0) for f in fruits]
        rv = [next((v for k, v in per.items() if norm[k] == f"rotten{f}"), 0) for f in fruits]

        st.subheader(f"Boxes per fruit — fresh vs rotten ({split})")
        fig, ax = plt.subplots(figsize=(10, 4))
        x = range(len(fruits))
        ax.bar([i - 0.2 for i in x], fv, width=0.4, color="#2ECC71", label="fresh")
        ax.bar([i + 0.2 for i in x], rv, width=0.4, color="#A93226", label="rotten")
        ax.set_xticks(list(x), fruits, rotation=45, ha="right")
        ax.set_ylabel("Number of boxes")
        ax.legend()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(f"{stats[split]['images']} images, {stats[split]['boxes']} boxes, "
                   f"{stats[split]['empty']} empty, avg {stats[split]['boxes']/max(stats[split]['images'],1):.2f} boxes/img")

        st.subheader("Browse samples")
        cls = st.selectbox("Class", names)
        cid = names.index(cls)
        shown = 0
        cols = st.columns(4)
        for img in sorted((RAW / split / "images").iterdir()):
            if shown >= 8:
                break
            lab = RAW / split / "labels" / (img.stem + ".txt")
            if not lab.exists():
                continue
            boxes = []
            for line in lab.read_text().splitlines():
                p = line.split()
                if int(p[0]) == cid:
                    boxes.append((float(p[1]), float(p[2]), float(p[3]), float(p[4])))
            if not boxes:
                continue
            im = Image.open(img).convert("RGB")
            W, H = im.size
            d = ImageDraw.Draw(im)
            for cx, cy, bw, bh in boxes:
                d.rectangle([(cx - bw / 2) * W, (cy - bh / 2) * H,
                             (cx + bw / 2) * W, (cy + bh / 2) * H], outline="red", width=3)
            cols[shown % 4].image(im, caption=img.name, width="stretch")
            shown += 1

        st.subheader("Where are the boxes? (center positions)")
        df = box_centers(split, names)
        st.scatter_chart(df, x="cx", y="cy", color="class", width="stretch", height=400)
        st.caption("Uniform cloud = no positional bias. Clusters at edges would warn of framing bias.")

        proc = ROOT / "data" / "processed"
        st.subheader("Crowdedness, leakage & color")
        if (proc / "eda_crowdedness.png").exists():
            st.image(str(proc / "eda_crowdedness.png"), caption="Images by box count", width="stretch")
        summ = {}
        if (proc / "eda_summary.json").exists():
            import json as _json
            summ = _json.loads((proc / "eda_summary.json").read_text())
        if summ.get("cross_split_dupes"):
            st.markdown("**Cross-split near-duplicates** (leakage inflates mAP):")
            st.table([{"pair": k, "pairs": v} for k, v in summ["cross_split_dupes"].items()])
        if summ.get("brightness"):
            b = summ["brightness"]
            st.markdown(f"**Box-crop brightness:** fresh {b['fresh']['mean']} vs rotten {b['rotten']['mean']}. "
                        "Clear gap = learnable cue; overlap = needs stronger augmentation.")
        if summ.get("occlusion"):
            o = summ["occlusion"]
            st.markdown(f"**Occlusion:** mean max box-IoU **{o['mean_max_iou']}**, crowded share **{o['crowded_share']}**.")
        if summ.get("thin_eval"):
            st.warning("Thin eval coverage — don't trust: " + "; ".join(summ["thin_eval"]))

    # ─── Basket detector ───
    elif page == "Basket detector":
        model, wmsg = det_model()
        st.info(f"Weights: `{wmsg}`")
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
        up = st.file_uploader("Upload a basket photo", type=["jpg", "jpeg", "png"])
        if up:
            img = Image.open(BytesIO(up.read())).convert("RGB")
            r = model.predict(img, conf=conf, verbose=False)[0]
            dets = [(int(b.cls), float(b.conf), [float(v) for v in b.xyxy[0].tolist()]) for b in r.boxes]
            rotten = sum(1 for c, _, _ in dets if "rotten" in names[c].lower())
            c1, c2, c3 = st.columns(3)
            c1.metric("Detections", len(dets))
            c2.metric("Rotten", rotten)
            c3.metric("Action", "REMOVE_ROTTEN" if rotten else "OK")
            st.image(draw_boxes(img.copy(), dets, names), width="stretch", caption="Detection result")
            st.table([{"label": names[c], "confidence": round(cf, 3)} for c, cf, _ in dets])

    # ─── Versions ───
    elif page == "Versions":
        import versioning as v
        st.subheader("📦 Data Versions — Git + DVC")
        st.caption("Save a version: data → DVC, metadata → Git, readable tag. Browse and load past versions.")
        versions = v.list_versions()
        if versions:
            st.write("**Existing versions**")
            table_rows = []
            for x in versions:
                p = x["params"]
                params_str = json.dumps(p, indent=0) if p else "—"
                table_rows.append({"tag": x["tag"], "message": x["message"],
                                   "date": x["date"], "params": params_str})
            st.dataframe(table_rows, width="stretch", hide_index=True)
        else:
            st.info("No versions tagged yet.")

        st.divider()
        st.subheader("💾 Save as new version")
        default_tag = v.next_version([x["tag"] for x in versions])
        tag = st.text_input("Version tag", value=default_tag)
        message = st.text_input("Commit message", "dataset version")

        st.markdown("**Parameters** (optional)")
        params_text = st.text_area(
            "Parameters (JSON)",
            value='{"scaler": "standard", "split": 0.2}',
            height=100,
            label_visibility="collapsed",
            help='Record the preprocessing/model parameters that produced this dataset version. '
                 'Example: {"scaler": "standard", "split": 0.2, "imgsz": 640}. '
                 'Leave empty if not applicable.',
        )
        params = {}
        params_valid = True
        if params_text.strip():
            try:
                params = json.loads(params_text)
                st.code(params_text, language="json", line_numbers=True)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
                params_valid = False
        if st.button("Save as new version", type="primary", disabled=not params_valid):
            if params_valid:
                with st.spinner("Running dvc add + git commit + git tag..."):
                    try:
                        v.version_data(tag, message, params)
                        st.success(f"Saved version {tag}")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

        st.divider()
        st.subheader("📂 Load a past version")
        if versions:
            load_tag = st.selectbox("Tag", [x["tag"] for x in versions])
            if st.button("Load this version"):
                with st.spinner("git checkout + dvc checkout..."):
                    try:
                        v.load_version(load_tag)
                        st.success(f"Loaded version {load_tag}")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
            if st.button("Back to current branch"):
                try:
                    b = v.back_to_head()
                    st.success(f"Back on {b['branch']}")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
        else:
            st.info("Nothing to load yet.")

    # ─── Config & targets ───
    elif page == "Config & targets":
        st.subheader("⚙️ Edit config (configs/base.yaml)")
        cfg_path = ROOT / "configs" / "base.yaml"
        cfg = yaml.safe_load(cfg_path.read_text())

        st.markdown("**Training**")
        col1, col2, col3 = st.columns(3)
        models = ["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo11s.pt"]
        cfg["train"]["model"] = col1.selectbox("Model", models,
                                                index=models.index(cfg["train"].get("model", "yolov8n.pt")))
        cfg["train"]["epochs"] = col2.number_input("Epochs", min_value=1, max_value=500,
                                                    value=int(cfg["train"].get("epochs", 50)))
        cfg["train"]["imgsz"] = col3.number_input("Image size", min_value=320, max_value=1280,
                                                   value=int(cfg["train"].get("imgsz", 640)))
        cfg["train"]["batch"] = st.number_input("Batch size", min_value=1, max_value=128,
                                                 value=int(cfg["train"].get("batch", 16)))

        st.markdown("**Evaluation targets**")
        col4, col5 = st.columns(2)
        cfg["evaluate"]["target_map50"] = col4.number_input("Target mAP@50", min_value=0.0, max_value=1.0,
                                                             value=float(cfg["evaluate"].get("target_map50", 0.579)),
                                                             step=0.01)
        cfg["evaluate"]["target_rotten_recall"] = col5.number_input("Target rotten recall", min_value=0.0,
                                                                     max_value=1.0,
                                                                     value=float(
                                                                         cfg["evaluate"].get("target_rotten_recall",
                                                                                               0.85)),
                                                                     step=0.01)

        st.markdown("**Prediction / API**")
        col6, col7 = st.columns(2)
        cfg["predict"]["conf"] = col6.number_input("Predict confidence", min_value=0.01, max_value=1.0,
                                                    value=float(cfg["predict"].get("conf", 0.35)), step=0.05)
        cfg["api"]["conf"] = col7.number_input("API confidence", min_value=0.01, max_value=1.0,
                                                value=float(cfg["api"].get("conf", 0.35)), step=0.05)

        st.markdown("**Preview**")
        st.code(yaml.safe_dump(cfg, sort_keys=False), language="yaml")

        if st.button("Save config", type="primary"):
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            st.success("configs/base.yaml saved")

# ══════════════════════════════════════════════════════════════════════════════
# TABULAR SECTION
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.title("📊 Crop Recommendation — Tabular Console")
    st.caption("7 soil/climate features → best crop (22 classes). Target: `label` (crop name).")
    tpage = st.sidebar.radio("Page", ["Overview", "Pipeline", "Analysis"])
    raw, target = tab_raw(), "label"

    if tpage == "Overview":
        st.subheader("About this dataset")
        st.markdown("""
        **Crop Recommendation Dataset** (Kaggle: atharvaingle, Apache 2.0)

        **Purpose:** Help farmers and agricultural advisors decide which crop to
        plant on a given field by learning the soil-nutrient and climate conditions
        under which each crop thrives. Built from Indian rainfall, climate and
        fertilizer records.

        **Why it matters:** Wrong crop choice leads to low yields, wasted fertilizer
        and financial loss — especially for smallholder farmers. A data-driven
        recommendation turns 7 simple field measurements into an actionable planting
        decision, and serves as a classic multi-class classification benchmark (22 crops).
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
        rainfall=203mm → rice`.
        """)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", len(raw))
        c2.metric("Columns", len(raw.columns))
        c3.metric("Missing cells", int(raw.isnull().sum().sum()))
        c4.metric("Target classes", raw[target].nunique())
        st.subheader("Data preview")
        st.dataframe(raw.head(20), width="stretch", hide_index=True)

    elif tpage == "Pipeline":
        st.sidebar.markdown("**Preprocessing parameters**")
        drop_cols = st.sidebar.multiselect("Drop columns", ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
        scaler = st.sidebar.selectbox("Scaler", ["standard", "minmax", "robust", "none"])
        outliers = st.sidebar.radio("Outliers", ["none", "iqr", "zscore"])
        test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.2, 0.05)
        try:
            X_tr, X_te, y_tr, y_te, m, X_full, y_full = apply_pipeline(raw, target, scaler, outliers, test_size, drop_cols)
        except Exception as e:
            st.error(f"Pipeline error: {e}"); st.stop()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows before", m["rows_before"])
        c2.metric("Rows after", m["rows_after"])
        c3.metric("Removed", f"{m['removed']} ({m['pct_removed']}%)")
        c4.metric("Features", m["n_features"])
        cfg = {"data": {"path": str(CSV_PATH)}, "preprocessing": {"scaler": scaler, "drop_cols": drop_cols},
               "outliers": {"method": outliers}, "split": {"test_size": test_size, "random_state": 42}}
        st.code(yaml.safe_dump(cfg, sort_keys=False), language="yaml")
        st.markdown(f"**Split:** {m['n_train']} train / {m['n_test']} test")
        st.subheader("Before vs After")
        col_raw, col_proc = st.columns(2)
        with col_raw:
            st.markdown("**Raw**")
            st.dataframe(raw.drop(columns=[target]).head(10), width="stretch", hide_index=True)
        with col_proc:
            st.markdown("**Processed**")
            proc_df = pd.concat([X_full.head(10).reset_index(drop=True),
                                 pd.DataFrame({target: y_full.head(10).values})], axis=1)
            st.dataframe(proc_df, width="stretch", hide_index=True)
        out = pd.concat([X_full, pd.Series(y_full, name=target)], axis=1)
        st.download_button("Download processed CSV", out.to_csv(index=False), "data_processed.csv", "text/csv")

    else:  # Analysis
        st.subheader("Distribution")
        feat = st.selectbox("Feature", ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
        fig, ax = plt.subplots(figsize=(8, 3))
        raw[feat].hist(bins=30, ax=ax, color="#4F46E5", edgecolor="white")
        ax.set_title(f"{feat} distribution")
        st.pyplot(fig, width="stretch"); plt.close(fig)

        st.subheader("Class balance")
        vc = raw[target].value_counts()
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.bar(vc.index, vc.values, color="#EF4444")
        ax.set_title("Samples per crop")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig, width="stretch"); plt.close(fig)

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
        st.pyplot(fig, width="stretch"); plt.close(fig)

        st.subheader("Feature vs Target (ANOVA)")
        from scipy import stats
        rows = []
        for col in num_cols:
            groups = [g[col].values for _, g in raw.groupby(target)]
            f, p = stats.f_oneway(*groups)
            rows.append({"feature": col, "F": round(f, 1), "p": f"{p:.2e}"})
        st.dataframe(pd.DataFrame(rows).sort_values("F", ascending=False), width="stretch", hide_index=True)
        st.caption("Higher F = more discriminative for crop classification")
