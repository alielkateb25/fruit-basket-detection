"""Git + DVC versioning for the detection dataset.

Called from the Streamlit dashboard. Each version does:
  1. dvc add data          -> data goes to DVC
  2. write versions.json   -> parameters recorded
  3. git add + commit      -> metadata goes to Git
  4. git tag <tag>         -> readable version tag
Past versions can be browsed and loaded (git checkout + dvc checkout).
"""
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = "data"
VERSIONS_FILE = ROOT / "versions.json"


def _dvc_bin() -> str:
    exe = shutil.which("dvc")
    if exe:
        return exe
    for cand in (Path.home() / ".local/bin/dvc", Path("/usr/bin/dvc")):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("dvc executable not found on PATH")


def _run(args, check: bool = True):
    return subprocess.run(args, cwd=str(ROOT), check=check, capture_output=True, text=True)


def read_versions() -> dict:
    if VERSIONS_FILE.exists():
        return json.loads(VERSIONS_FILE.read_text())
    return {}


def _tag_key(tag: str):
    try:
        return [int(p) for p in tag.lstrip("v").split(".")]
    except Exception:
        return [0]


def next_version(existing_tags) -> str:
    """Suggest the next tag: v1.1 -> v1.2 (or v1.1 if none exist)."""
    tags = [t for t in existing_tags if t.startswith("v")]
    if not tags:
        return "v1.1"
    latest = sorted(tags, key=_tag_key)[-1]
    try:
        major, minor = latest.lstrip("v").split(".")
        return f"v{major}.{int(minor) + 1}"
    except Exception:
        return "v1.1"


def list_versions():
    tags = _run(["git", "tag"], check=False).stdout.split()
    recorded = read_versions()
    out = []
    for t in sorted(tags, key=_tag_key):
        rec = recorded.get(t, {})
        date = _run(["git", "log", "-1", "--format=%ci", t], check=False).stdout.strip()
        out.append({"tag": t, "message": rec.get("message", ""),
                    "params": rec.get("params", {}), "date": date[:10]})
    return out


def version_data(tag: str, message: str, params: dict | None = None) -> dict:
    """Create a new data version: DVC add + git commit + git tag + record params."""
    tag = (tag or "").strip()
    if not tag:
        raise ValueError("version tag required")
    if tag in _run(["git", "tag"], check=False).stdout.split():
        raise ValueError(f"tag '{tag}' already exists")

    # 1. data -> DVC
    _run([_dvc_bin(), "add", DATA_DIR])
    # 2. record parameters
    versions = read_versions()
    versions[tag] = {"message": message, "params": params or {},
                     "created": datetime.now().isoformat(timespec="seconds")}
    VERSIONS_FILE.write_text(json.dumps(versions, indent=2))
    # 3. metadata -> Git, 4. readable tag
    _run(["git", "add", "data.dvc", "versions.json"])
    _run(["git", "commit", "-m", f"{message} [version {tag}]"])
    _run(["git", "tag", tag])
    return {"tag": tag, "message": message}


def load_version(tag: str) -> dict:
    """Check out a past version: git checkout + dvc checkout."""
    _run(["git", "checkout", tag])
    _run([_dvc_bin(), "checkout"])
    return {"tag": tag}


def back_to_head() -> dict:
    """Return to the working branch after browsing a past version."""
    current = _run(
        ["git", "symbolic-ref", "--short", "HEAD"], check=False
    ).stdout.strip()
    if current:
        _run(["git", "checkout", current])
    else:
        # HEAD is detached; try common branch names
        for b in ("main", "master"):
            try:
                _run(["git", "checkout", b], check=True)
                current = b
                break
            except Exception:
                continue
        else:
            raise RuntimeError("Could not find a branch to return to")
    _run([_dvc_bin(), "checkout"])
    return {"branch": current or "main"}
