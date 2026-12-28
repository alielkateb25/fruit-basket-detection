"""Git + DVC versioning for the detection dataset.

Called from the Streamlit dashboard. Each version does:
  1. dvc add data          -> data goes to DVC
  2. write versions.json   -> parameters recorded
  3. git add + commit      -> metadata goes to Git
  4. git tag <tag>         -> readable version tag
Past versions can be browsed and loaded (git checkout + dvc checkout).
"""
import json
import os
import shutil
import subprocess
import sys as _sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = "data"
VERSIONS_FILE = ROOT / "versions.json"


def _dvc_bin() -> str:
    """Locate a working dvc executable.

    Prefer the dvc shipped next to the running Python interpreter (the
    project venv), since shutil.which("dvc") can resolve to a stale
    system dvc whose Python package is not installed.
    """
    cand = os.path.join(os.path.dirname(_sys.executable), "dvc")
    if os.path.exists(cand):
        return cand
    exe = shutil.which("dvc")
    if exe:
        return exe
    for c in (os.path.expanduser("~/.local/bin/dvc"), "/usr/bin/dvc"):
        if os.path.exists(c):
            return c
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
    # 5. push git commit + tag to remote
    _branch = _run(["git", "branch", "--show-current"], check=False).stdout.strip()
    if not _branch:
        # HEAD detached (e.g. on a tag); fall back to main
        _branch = "main"
    _run(["git", "push", "origin", _branch])
    _run(["git", "push", "origin", tag])
    # 6. push data to DVC remote
    _run([_dvc_bin(), "push"])
    return {"tag": tag, "message": message, "branch": _branch}


def load_version(tag: str) -> dict:
    """Load a past data version: restore data.dvc + versions.json from tag, then dvc checkout."""
    # Checkout only the version-tracking files (won't fail on unrelated uncommitted changes)
    _run(["git", "checkout", tag, "--", "data.dvc", "versions.json"])
    _run([_dvc_bin(), "checkout"])
    return {"tag": tag}


def back_to_head() -> dict:
    """Restore data/ to the current branch's committed version."""
    _run(["git", "checkout", "HEAD", "--", "data.dvc", "versions.json"])
    _run([_dvc_bin(), "checkout"])
    branch = _run(["git", "branch", "--show-current"], check=False).stdout.strip()
    return {"branch": branch or "main"}
