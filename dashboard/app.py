"""Fresh Fruit MLOps — unified dashboard.
Detection (YOLO basket) + Tabular (Crop Recommendation) in one app.
Run: .venv/bin/python -m streamlit run dashboard/app.py
"""
import json
import subprocess
import shutil
import glob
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
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
RAW = ROOT / "data" / "raw"
CSV_PATH = ROOT / "tabular_analysis" / "data" / "Crop_recommendation.csv"
RUNS_DETECT = ROOT / "runs" / "detect"
TRANSFORMED_DIR = RAW / "transformed"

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
# HELPERS — IMAGE TRANSFORMATIONS (augmentation)
# ═══════════════════════════════════════════════════════════════════════════════


def salt_pepper_noise(img: Image.Image, amount: float = 0.02) -> Image.Image:
    """Add salt & pepper noise to an RGB PIL image."""
    arr = np.array(img.convert("RGB")).astype(np.float32)
    total = arr.shape[0] * arr.shape[1]
    n = int(total * amount)
    coords = [np.random.randint(0, dim, n) for dim in arr.shape[:2]]
    salt = np.random.rand(n) < 0.5
    for i in range(n):
        y, x = coords[0][i], coords[1][i]
        arr[y, x] = 255 if salt[i] else 0
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def apply_transform(img: Image.Image, kind: str, **params) -> Image.Image:
    img = img.convert("RGB")
    if kind == "none":
        return img
    if kind == "scale":
        s = float(params.get("scale", 1.0))
        w, h = img.size
        return img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
    if kind == "rotate":
        ang = float(params.get("angle", 0))
        return img.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(0, 0, 0))
    if kind == "zoom":
        z = float(params.get("zoom", 1.0))
        w, h = img.size
        nw, nh = max(1, int(w / z)), max(1, int(h / z))
        left, top = (w - nw) // 2, (h - nh) // 2
        return img.crop((left, top, left + nw, top + nh)).resize((w, h), Image.Resampling.LANCZOS)
    if kind == "noise":
        return salt_pepper_noise(img, amount=float(params.get("amount", 0.02)))
    if kind == "brightness":
        return ImageEnhance.Brightness(img).enhance(float(params.get("factor", 1.0)))
    if kind == "contrast":
        return ImageEnhance.Contrast(img).enhance(float(params.get("factor", 1.0)))
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(params.get("radius", 2))))
    if kind == "flip_h":
        return ImageOps.mirror(img)
    if kind == "flip_v":
        return ImageOps.flip(img)
    if kind == "grayscale":
        return ImageOps.grayscale(img).convert("RGB")
    return img


def augment_dataset(splits, class_names, chain):
    """Apply transform chain to images in splits matching class_names.
    Appends augmented images (+ copied labels) into the same split dirs.
    Returns the number of augmented images created."""
    import yaml as _yaml
    _names = _yaml.safe_load((RAW / "data.yaml").read_text()).get("names", [])
    target_ids = None
    if class_names:
        target_ids = {_names.index(c) for c in class_names if c in _names}
    total = 0
    for split in splits:
        imgdir = RAW / split / "images"
        lbldir = RAW / split / "labels"
        if not imgdir.exists():
            continue
        for img in sorted(imgdir.iterdir()):
            if not img.is_file() or img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lab = lbldir / (img.stem + ".txt")
            ids = set()
            if lab.exists() and lab.stat().st_size:
                for line in lab.read_text().splitlines():
                    line = line.strip()
                    if line:
                        try:
                            ids.add(int(line.split()[0]))
                        except Exception:
                            pass
            if target_ids is not None and not (ids & target_ids):
                continue
            im = Image.open(img).convert("RGB")
            out = im
            for step in chain:
                out = apply_transform(out, step["kind"], **step["params"])
            tag = "_".join(s["kind"][:3] for s in chain) or "aug"
            stem = f"aug_{tag}_{img.stem}"
            out_path = imgdir / f"{stem}.jpg"
            lab_path = lbldir / f"{stem}.txt"
            out.save(out_path, format="JPEG")
            if lab.exists():
                lab_path.write_text(lab.read_text())
            else:
                lab_path.write_text("")
            total += 1
    return total


TRANSFORM_KINDS = [
    ("none", "None (original)"),
    ("scale", "Scaling"),
    ("rotate", "Rotation"),
    ("zoom", "Zoom / crop"),
    ("noise", "Salt & Pepper noise"),
    ("brightness", "Brightness"),
    ("contrast", "Contrast"),
    ("blur", "Gaussian blur"),
    ("flip_h", "Flip horizontal"),
    ("flip_v", "Flip vertical"),
    ("grayscale", "Grayscale"),
]
TF_LABEL_TO_KIND = {label: kind for kind, label in TRANSFORM_KINDS}


# HELPERS — MODEL SELECTION (inference by run id / weights path)
# ═══════════════════════════════════════════════════════════════════════════════


@st.cache_resource(show_spinner=False)
def load_det_model(weights: str):
    from ultralytics import YOLO
    path = weights if weights and Path(weights).exists() else "yolov8n.pt"
    return YOLO(path), str(path)


def list_trained_models():
    """Return list of (label, weights_path) for trained YOLO runs + default."""
    found = []
    for w in sorted(glob.glob(str(RUNS_DETECT / "*" / "weights" / "best.pt"))):
        p = Path(w)
        run = p.parent.parent.name
        found.append((f"{run} → best.pt", str(p)))
    found.insert(0, ("Default (yolov8n.pt)", "yolov8n.pt"))
    return found


def list_mlflow_runs(experiment_name: str = "fresh-fruit-yolo"):
    """List finished MLflow runs: (run_id, name, start_time, metrics)."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        exp = client.get_experiment_by_name(experiment_name)
        if exp is None:
            return []
        runs = client.search_runs(experiment_ids=[exp.experiment_id])
        out = []
        for r in runs:
            info = r.info
            m = r.data.metrics
            out.append({
                "run_id": info.run_id,
                "name": info.run_name or info.run_id[:8],
                "status": info.status,
                "start": info.start_time,
                "map50": m.get("map50", m.get("eval_map50")),
            })
        out.sort(key=lambda x: x["start"], reverse=True)
        return out
    except Exception:
        return []


def mlflow_run_weights(run_id: str):
    """Try to resolve a best.pt artifact path from an MLflow run."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        run = client.get_run(run_id)
        arts = client.list_artifacts(run_id)
        for a in arts:
            if a.path.endswith("best.pt") or a.path.endswith("weights/best.pt"):
                return a.path
    except Exception:
        pass
    return None


# HELPERS — AZURE BLOB STORAGE (DVC remote) PUSH
# ═══════════════════════════════════════════════════════════════════════════════


def dvc_push() -> str:
    """Push DVC-tracked data to the configured Azure remote. Returns output text."""
    exe = shutil.which("dvc")
    if not exe:
        raise RuntimeError("dvc executable not found on PATH")
    res = subprocess.run([exe, "push"], cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "dvc push failed")
    return res.stdout.strip()


def dvc_add_data() -> str:
    exe = shutil.which("dvc")
    if not exe:
        raise RuntimeError("dvc executable not found on PATH")
    res = subprocess.run([exe, "add", "data"], cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "dvc add failed")
    return res.stdout.strip()


# HELPERS — TABULAR
# ═══════════════════════════════════════════════════════════════════════════════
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
    page = st.sidebar.radio("Page", ["Overview", "EDA explorer", "Basket detector", "Transformations", "Train & Eval", "Versions", "Config & targets"])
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

    # ─── Transformations ───
    elif page == "Transformations":
        st.subheader("🔧 Image transformations (augmentation preview)")
        st.caption("Upload an image, chain transformations, preview the result, and save + push to Azure Blob Storage.")
        up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="tf_upload")
        if "tf_chain" not in st.session_state:
            st.session_state.tf_chain = []
        c_left, c_right = st.columns([1, 2])
        with c_left:
            st.markdown("**Add a transform**")
            kind = st.selectbox("Transform", [k[1] for k in TRANSFORM_KINDS], key="tf_kind")
            kind_key = TF_LABEL_TO_KIND[kind]
            params = {}
            if kind_key == "scale":
                params["scale"] = st.slider("Scale factor", 0.3, 2.0, 1.0, 0.1)
            elif kind_key == "rotate":
                params["angle"] = st.slider("Angle (deg)", -180, 180, 0, 5)
            elif kind_key == "zoom":
                params["zoom"] = st.slider("Zoom factor", 1.0, 4.0, 1.5, 0.1)
            elif kind_key == "noise":
                params["amount"] = st.slider("Salt & pepper amount", 0.0, 0.5, 0.02, 0.01)
            elif kind_key in ("brightness", "contrast"):
                params["factor"] = st.slider("Factor", 0.1, 3.0, 1.0, 0.1)
            elif kind_key == "blur":
                params["radius"] = st.slider("Blur radius", 0.0, 10.0, 2.0, 0.5)
            if st.button("Add to chain", width="stretch"):
                st.session_state.tf_chain.append({"kind": kind_key, "params": params})
                st.rerun()
        st.markdown("**Transform chain**")
        if st.session_state.tf_chain:
            for i, step in enumerate(st.session_state.tf_chain):
                cc1, cc2, cc3 = st.columns([3, 1, 1])
                cc1.code(f"{step['kind']} {step['params']}")
                if cc2.button("↑", key=f"tf_up_{i}"):
                    st.session_state.tf_chain.insert(max(0, i - 1), st.session_state.tf_chain.pop(i))
                    st.rerun()
                if cc3.button("×", key=f"tf_del_{i}"):
                    st.session_state.tf_chain.pop(i)
                    st.rerun()
            if st.button("Clear chain", width="stretch"):
                st.session_state.tf_chain = []
                st.rerun()
        else:
            st.info("No transforms added yet.")
        with c_right:
            if up:
                img = Image.open(BytesIO(up.read())).convert("RGB")
                out = img
                for step in st.session_state.tf_chain:
                    out = apply_transform(out, step["kind"], **step["params"])
                c1, c2 = st.columns(2)
                c1.image(img, caption="Original", width="stretch")
                c2.image(out, caption="Transformed", width="stretch")
                buf = BytesIO()
                out.save(buf, format="JPEG")
                st.download_button("Download transformed image", buf.getvalue(), "transformed.jpg", "image/jpeg",
                                   width="stretch")
                st.divider()
                st.markdown("**Save & push to Azure Blob Storage**")
                save_name = st.text_input("Filename (in data/raw/transformed/images/)", value="transformed.jpg")
                if st.button("Save transformed image + push to Azure", type="primary", width="stretch"):
                    try:
                        TRANSFORMED_DIR.mkdir(parents=True, exist_ok=True)
                        (TRANSFORMED_DIR / "images").mkdir(parents=True, exist_ok=True)
                        (TRANSFORMED_DIR / "labels").mkdir(parents=True, exist_ok=True)
                        out.save(TRANSFORMED_DIR / "images" / save_name, format="JPEG")
                        (TRANSFORMED_DIR / "labels" / (Path(save_name).stem + ".txt")).write_text("")
                        add_out = dvc_add_data()
                        push_out = dvc_push()
                        st.success("Saved to data/ and pushed to Azure Blob Storage.")
                        with st.expander("DVC output"):
                            st.text(add_out)
                            st.text(push_out)
                    except Exception as e:
                        st.error(f"Failed: {e}")
            else:
                st.info("Upload an image to preview transforms.")

    # ─── Basket detector ───
    elif page == "Basket detector":
        st.markdown("### Model selection")
        col_m1, col_m2 = st.columns([2, 1])
        src = col_m1.radio("Weights source", ["Trained run (runs/detect)", "MLflow run id", "Default yolov8n.pt"],
                           horizontal=True, label_visibility="collapsed")
        weights = "yolov8n.pt"
        if src == "Trained run (runs/detect)":
            trained = list_trained_models()
            pick = col_m2.selectbox("Trained run", [t[0] for t in trained],
                                    index=0, label_visibility="collapsed")
            weights = dict(trained)[pick]
        elif src == "MLflow run id":
            runs = list_mlflow_runs()
            if runs:
                run_opts = {f"{r['name']} ({r['run_id'][:8]}) map50={r['map50']}": r["run_id"] for r in runs}
                rpick = col_m2.selectbox("MLflow run", list(run_opts.keys()), label_visibility="collapsed")
                rid = run_opts[rpick]
                art = mlflow_run_weights(rid)
                weights = art if art else f"runs/detect/{rid}/weights/best.pt"
                st.caption(f"Run id: `{rid}` → weights: `{weights}`")
            else:
                st.info("No MLflow runs found for experiment 'fresh-fruit-yolo'.")
        model, wmsg = load_det_model(weights)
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
        st.subheader("☁️ Azure Blob Storage (DVC remote)")
        st.caption("Push the current DVC-tracked data/ to the configured Azure remote manually.")
        col_a, col_b = st.columns([2, 1])
        try:
            import configparser
            cp = configparser.ConfigParser()
            cp.read(ROOT / ".dvc" / "config")
            remote = None
            for sec in cp.sections():
                if sec.startswith('remote "'):
                    remote = cp[sec].get("url")
                    break
            col_a.code(f"Remote: {remote or 'not configured'}")
        except Exception:
            col_a.code("Remote: could not read .dvc/config")
        if col_b.button("Push data to Azure now", width="stretch"):
            try:
                out = dvc_push()
                st.success("Pushed to Azure Blob Storage.")
                st.text(out)
            except Exception as e:
                st.error(f"Push failed: {e}")

        st.divider()
        st.subheader("💾 Save as new version")
        mode = st.radio("Mode", ["Save current data as-is", "Apply transforms then save"],
                        horizontal=True, index=0)
        default_tag = v.next_version([x["tag"] for x in versions])
        tag = st.text_input("Version tag", value=default_tag)
        message = st.text_input("Commit message", "dataset version")

        chain = []
        if mode == "Apply transforms then save":
            st.markdown("**Dataset transforms (applied to whole dataset before versioning)**")
            col_s, col_c = st.columns(2)
            splits = col_s.multiselect("Splits", ["train", "valid", "test"],
                                       default=["train"])
            class_names = col_c.multiselect("Classes to augment (empty = all)", names,
                                            default=[])
            st.markdown("**Transform chain**")
            if "ver_chain" not in st.session_state:
                st.session_state.ver_chain = []
            vc_left, vc_right = st.columns([1, 2])
            with vc_left:
                vkind = st.selectbox("Transform", [k[1] for k in TRANSFORM_KINDS],
                                     key="ver_tf_kind")
                vkey = TF_LABEL_TO_KIND[vkind]
                vparams = {}
                if vkey == "scale":
                    vparams["scale"] = st.slider("Scale factor", 0.3, 2.0, 1.0, 0.1,
                                                 key="ver_tf_scale")
                elif vkey == "rotate":
                    vparams["angle"] = st.slider("Angle (deg)", -180, 180, 0, 5,
                                                 key="ver_tf_angle")
                elif vkey == "zoom":
                    vparams["zoom"] = st.slider("Zoom factor", 1.0, 4.0, 1.5, 0.1,
                                                key="ver_tf_zoom")
                elif vkey == "noise":
                    vparams["amount"] = st.slider("Salt & pepper amount", 0.0, 0.5, 0.02,
                                                  0.01, key="ver_tf_noise")
                elif vkey in ("brightness", "contrast"):
                    vparams["factor"] = st.slider("Factor", 0.1, 3.0, 1.0, 0.1,
                                                  key="ver_tf_factor")
                elif vkey == "blur":
                    vparams["radius"] = st.slider("Blur radius", 0.0, 10.0, 2.0, 0.5,
                                                  key="ver_tf_blur")
                if st.button("Add to chain", key="ver_add_chain", width="stretch"):
                    st.session_state.ver_chain.append({"kind": vkey, "params": vparams})
                    st.rerun()
            chain = st.session_state.ver_chain
            if chain:
                for i, step in enumerate(chain):
                    cc1, cc2, cc3 = st.columns([3, 1, 1])
                    cc1.code(f"{step['kind']} {step['params']}")
                    if cc2.button("↑", key=f"ver_up_{i}"):
                        st.session_state.ver_chain.insert(max(0, i - 1),
                                                          st.session_state.ver_chain.pop(i))
                        st.rerun()
                    if cc3.button("×", key=f"ver_del_{i}"):
                        st.session_state.ver_chain.pop(i)
                        st.rerun()
            else:
                st.info("No transforms added yet.")
            st.caption("Augmented images are appended to the selected splits with their labels copied. "
                       "Geometric transforms keep boxes as-is (visual augmentation).")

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

        btn_label = "Create version" if mode == "Save current data as-is" else "Apply transforms & create version"
        if st.button(btn_label, type="primary", disabled=not params_valid, width="stretch"):
            if params_valid:
                with st.spinner("Applying transforms + dvc add + git commit + tag + dvc push to Azure..."):
                    try:
                        augmented = 0
                        ok = True
                        if mode == "Apply transforms then save":
                            if not splits:
                                st.error("Select at least one split.")
                                ok = False
                            else:
                                augmented = augment_dataset(splits, class_names, chain)
                                st.info(f"Augmented {augmented} images.")
                        if ok:
                            params_record = dict(params)
                            params_record["transforms"] = chain
                            params_record["mode"] = mode
                            v.version_data(tag, message, params_record)
                            st.success(
                                f"Saved version {tag} "
                                f"({augmented} augmented images)" if augmented else
                                f"Saved version {tag}"
                            )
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

    # ─── Train & Eval ───
    elif page == "Train & Eval":
        st.subheader("🚀 Train & Evaluate — YOLO")
        st.caption("Select hyperparameters and a model, start training with MLflow tracking, then evaluate.")

        try:
            import mlflow as _mlflow
            mlflow_available = True
        except ImportError:
            mlflow_available = False
            st.warning("MLflow not installed. Training will run without experiment tracking.")

        with st.container(border=True):
            st.markdown("### Hyperparameters")
            col1, col2, col3 = st.columns(3)
            model = col1.selectbox("Model", ["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo11s.pt"],
                                   index=0)
            epochs = col2.number_input("Epochs", min_value=1, max_value=1000, value=50)
            imgsz = col3.number_input("Image size", min_value=320, max_value=1280, value=640)
            col4, col5, col6 = st.columns(3)
            batch = col4.number_input("Batch size", min_value=1, max_value=256, value=16)
            patience = col5.number_input("Early-stopping patience", min_value=0, max_value=200, value=15)
            close_mosaic = col6.number_input("Close mosaic (last N epochs)", min_value=0, max_value=100, value=10)

            device = st.selectbox("Device",
                                  ["Auto (cuda if available)", "0 (CUDA)", "cpu"],
                                  index=0,
                                  help="YOLO device string. 'Auto' lets ultralytics choose.")
            experiment_name = st.text_input("MLflow experiment", value="fresh-fruit-yolo")
            run_name = st.text_input("MLflow run name (optional)", value="")

        st.divider()

        col_run, col_eval = st.columns(2)
        with col_run:
            start_train = st.button("Start training", type="primary", width="stretch")
        with col_eval:
            run_eval = st.button("Run evaluation", width="stretch")

        # Persistent state across reruns
        if "train_results" not in st.session_state:
            st.session_state.train_results = None
        if "train_logs" not in st.session_state:
            st.session_state.train_logs = []
        if "eval_results" not in st.session_state:
            st.session_state.eval_results = None

        # ─── Training ───
        if start_train:
            params = {
                "model": model,
                "epochs": int(epochs),
                "imgsz": int(imgsz),
                "batch": int(batch),
                "patience": int(patience),
                "close_mosaic": int(close_mosaic),
                "project": str(ROOT / "runs" / "detect"),
                "name": "train",
                "mlflow_experiment": experiment_name,
                "_config_file": "dashboard",
            }
            dev = device.strip()
            if dev == "0 (CUDA)":
                params["device"] = "0"
            elif dev == "cpu":
                params["device"] = "cpu"

            use_mlflow = False
            if mlflow_available:
                try:
                    _mlflow.set_experiment(experiment_name)
                    _mlflow.start_run(run_name=run_name or None)
                    _mlflow.log_params({k: v for k, v in params.items() if not k.startswith("_")})
                    use_mlflow = True
                    st.session_state.train_logs.append(f"MLflow run started — experiment: {experiment_name}")
                except Exception as e:
                    st.session_state.train_logs.append(f"MLflow setup failed: {e}")

            data_yaml = ROOT / "data" / "raw" / "data.yaml"
            if not data_yaml.exists():
                st.error(f"Missing {data_yaml}. Run download + prepare scripts first.")
            else:
                # Validate CUDA availability before handing device to ultralytics
                import torch as _torch
                requested_dev = params.get("device")
                if requested_dev == "0" and not _torch.cuda.is_available():
                    st.warning(
                        "CUDA device '0' requested but PyTorch reports no CUDA devices. "
                        "Falling back to CPU — training will be slow."
                    )
                    params["device"] = "cpu"
                    train_kwargs_device = "cpu"
                else:
                    train_kwargs_device = requested_dev

                from ultralytics import YOLO
                from pathlib import Path as _P
                with st.spinner("Training in progress — this may take several minutes..."):
                    try:
                        m = YOLO(params["model"])
                        train_kwargs = dict(
                            data=str(data_yaml),
                            epochs=params["epochs"],
                            imgsz=params["imgsz"],
                            batch=params["batch"],
                            patience=params["patience"],
                            close_mosaic=params["close_mosaic"],
                            project=params["project"],
                            name=params["name"],
                        )
                        if train_kwargs_device:
                            train_kwargs["device"] = train_kwargs_device

                        results = m.train(**train_kwargs)
                        best = _P(params["project"]) / params["name"] / "weights" / "best.pt"

                        st.session_state.train_results = {
                            "best": str(best) if best.exists() else None,
                            "map50": float(results.box.map50) if hasattr(results, "box") else None,
                            "map50_95": float(results.box.map) if hasattr(results, "box") else None,
                            "precision": float(results.box.mp) if hasattr(results, "box") else None,
                            "recall": float(results.box.mr) if hasattr(results, "box") else None,
                        }
                        st.session_state.train_logs.append(f"Training complete — best: {best}")

                        if use_mlflow and best.exists():
                            try:
                                _mlflow.log_metrics({
                                    "map50": st.session_state.train_results["map50"],
                                    "map50_95": st.session_state.train_results["map50_95"],
                                    "precision": st.session_state.train_results["precision"],
                                    "recall": st.session_state.train_results["recall"],
                                })
                                _mlflow.log_artifact(str(best))
                                _mlflow.end_run()
                                st.session_state.train_logs.append("Metrics + weights logged to MLflow")
                            except Exception as e:
                                st.session_state.train_logs.append(f"MLflow logging failed: {e}")
                                try:
                                    _mlflow.end_run()
                                except Exception:
                                    pass

                        st.success("Training complete!")
                    except Exception as e:
                        st.error(f"Training failed: {e}")
                        st.session_state.train_logs.append(f"Training error: {e}")
                        try:
                            if use_mlflow:
                                _mlflow.end_run()
                        except Exception:
                            pass

        # ─── Training results display ───
        if st.session_state.train_results:
            r = st.session_state.train_results
            st.markdown("### Training Results")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("mAP@50", f"{r['map50']:.3f}" if r["map50"] is not None else "—")
            c2.metric("mAP@50-95", f"{r['map50_95']:.3f}" if r["map50_95"] is not None else "—")
            c3.metric("Precision", f"{r['precision']:.3f}" if r["precision"] is not None else "—")
            c4.metric("Recall", f"{r['recall']:.3f}" if r["recall"] is not None else "—")
            if r["best"]:
                st.markdown(f"**Best weights:** `{r['best']}`")

        # ─── Evaluation ───
        if run_eval:
            from ultralytics import YOLO
            from pathlib import Path as _P
            best_path = str(ROOT / "runs" / "detect" / "train" / "weights" / "best.pt")
            w = best_path if _P(best_path).exists() else "yolov8n.pt"
            with st.spinner("Evaluating..."):
                try:
                    m = YOLO(w)
                    metrics = m.val(data=str(ROOT / "data" / "raw" / "data.yaml"), imgsz=int(imgsz))
                    map50 = float(metrics.box.map50)
                    map50_95 = float(metrics.box.map)
                    st.session_state.eval_results = {
                        "map50": map50,
                        "map50_95": map50_95,
                        "precision": float(metrics.box.mp),
                        "recall": float(metrics.box.mr),
                        "weights": w,
                    }
                    st.success("Evaluation complete!")

                    if mlflow_available:
                        try:
                            _mlflow.set_experiment(experiment_name)
                            _mlflow.start_run(run_name=(run_name or "eval") + "_eval")
                            _mlflow.log_params({
                                "model": model,
                                "imgsz": int(imgsz),
                                "eval_weights": w,
                            })
                            _mlflow.log_metrics({
                                "eval_map50": map50,
                                "eval_map50_95": map50_95,
                                "eval_precision": float(metrics.box.mp),
                                "eval_recall": float(metrics.box.mr),
                            })
                            _mlflow.end_run()
                            st.session_state.train_logs.append("Evaluation logged to MLflow")
                        except Exception as e:
                            st.session_state.train_logs.append(f"Eval MLflow logging failed: {e}")
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")

        if st.session_state.eval_results:
            er = st.session_state.eval_results
            st.markdown("### Evaluation Results")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("mAP@50", f"{er['map50']:.3f}")
            c2.metric("mAP@50-95", f"{er['map50_95']:.3f}")
            c3.metric("Precision", f"{er['precision']:.3f}")
            c4.metric("Recall", f"{er['recall']:.3f}")
            target_map50 = 0.579
            ok = er["map50"] >= target_map50
            st.write(f"Target mAP@50 ≥ {target_map50}: {'✅ PASS' if ok else '❌ FAIL'}")
            st.markdown(f"**Weights:** `{er['weights']}`")

        # ─── Logs ───
        if st.session_state.train_logs:
            with st.expander("Training logs", expanded=False):
                for log in st.session_state.train_logs:
                    st.text(log)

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
