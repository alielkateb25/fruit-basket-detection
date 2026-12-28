# Fresh Fruit MLOps — project instructions (for agents)

Repo: `/home/alielkateb/Workspace/fresh-fruit-mlops`
Branch: `main` (remote `origin` = `https://github.com/alielkateb25/fruit-basket-detection.git`)
Stack: Python 3.11 (`.venv/` at repo root), Ultralytics YOLOv8, MLflow, Streamlit, FastAPI, DVC + dvc-azure, Roboflow SDK.

## How to run (IMPORTANT — read before any command)

The shell has `PYTHONPATH` set to a Hermes Python 3.14 site-packages directory:
```
/home/alielkateb/.hermes/installs/.../venv/lib/python3.14/site-packages
```
This contaminates the project's Python 3.11 venv and breaks `mlflow` (pydantic is pulled from Python 3.14, which is incompatible). **Always unset `PYTHONPATH`** when running project Python/Streamlit/MLflow commands:

```
cd /home/alielkateb/Workspace/fresh-fruit-mlops
env -u PYTHONPATH .venv/bin/python -m streamlit run dashboard/app.py
env -u PYTHONPATH .venv/bin/python src/train.py --model yolov8n.pt --epochs 5
env -u PYTHONPATH .venv/bin/python src/evaluate.py
```

Never run project commands with `PYTHONPATH` set — mlflow import will fail with a `pydantic`/`pydantic_core` error.

## Key files
- `dashboard/app.py` — Streamlit UI (Detection section only; tabular crop section removed)
- `src/train.py` — YOLO training with MLflow logging
- `src/evaluate.py` — mAP50/mAP50-95 + per-class AP validation
- `src/predict.py` — basket inference CLI
- `src/versioning.py` — DVC + git data versioning (`version_data`, `load_version`, `back_to_head`)
- `src/config.py` — `load(section)`: `configs/base.yaml` + CLI overrides (CLI wins)
- `configs/base.yaml` — train/eval/predict/api settings
- `data/raw/data.yaml` — 18 classes (IDs 0–17); `2 = fresh bellpepper`, `16 = rottenbellpepper`
- `.github/workflows/train.yml` — CI training on push to `main`

## DVC / Azure
- Remote `storagefreshfruit`: `azure://remotestorage/images`, account `storagefreshfruit`, SAS token embedded in gitignored `.dvc/config`
- `data.dvc` tracks `data/` (~360 MB, 19,695 files)
- `dvc` and `dvc-azure` must be installed in the venv for the app's push button to work (the CLI alone is not enough)

## Constraints
- Do NOT run the training pipeline or end-to-end/browser tests unless the user explicitly approves. Read-only inspection and import/build checks only.
- Do not commit credentials: `.env`, `.dvc/config` (SAS token), `data/` are gitignored.
- Keep `uv.lock`/`pyproject.toml` in sync if dependencies change.
