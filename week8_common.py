"""Shared Week 8 pieces: folders, the frozen tolerances, git helpers, small file helpers."""
import datetime
import json
import subprocess
from baseline_common import HERE, sha256_file

CFG8 = json.loads((HERE / "week8_config.json").read_text())
REPRO = HERE / "reproduction"
TOL_FILE = REPRO / "reproduction_tolerances.json"


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def load_tolerances():
    if not TOL_FILE.exists():
        raise SystemExit("Blocked: write the tolerances first (python week8_tolerances.py). The plan says tolerances come before any comparison.")
    return json.loads(TOL_FILE.read_text())


def git(*args):
    """Runs a git command in the project folder. Returns (ok, output). Never raises."""
    try:
        r = subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, timeout=60)
        return r.returncode == 0, r.stdout.strip()
    except Exception as e:
        return False, str(e)


def file_git_state(name):
    """'unchanged since commit abc1234', 'CHANGED since last commit' or 'not tracked by git'."""
    ok, h = git("log", "-1", "--format=%h", "--", name)
    if not ok or not h:
        return "not tracked by git"
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", name], cwd=HERE).returncode == 0
    return f"unchanged since commit {h}" if clean else f"CHANGED since commit {h}"


def short(path):
    return sha256_file(path)[:16]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
