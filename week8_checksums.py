"""Step 7: checksums. Writes artifact_checksums.csv with the sha256 of every file that is (or will be) in the repository,
and re-checks the hashes recorded at the Week 5 and Week 6 freezes.
python week8_checksums.py            writes the file
python week8_checksums.py --verify   compares the files on disk with artifact_checksums.csv (for example after a fresh clone)"""
import json
import sys
import pandas as pd
from baseline_common import HERE, sha256_file
from week8_common import git, now

SKIP_DIRS = {".git", "data", "__pycache__", ".ipynb_checkpoints"}
OUTFILE = HERE / "artifact_checksums.csv"


def repo_files():
    ok1, tracked = git("ls-files")
    ok2, new = git("ls-files", "--others", "--exclude-standard")
    if ok1:
        names = [f for f in (tracked.splitlines() + (new.splitlines() if ok2 else [])) if f]
        return sorted(set(f for f in names if (HERE / f).is_file())), "git (tracked plus new files that are not ignored)"
    names = []
    for p in HERE.rglob("*"):
        rel = p.relative_to(HERE)
        if p.is_file() and not set(rel.parts) & SKIP_DIRS and not rel.parts[0].startswith("data_publish") and p.suffix != ".zip" \
                and not (len(rel.parts) > 2 and rel.parts[0] == "reproduction" and p.suffixes[-2:] == [".csv", ".gz"]):
            names.append(str(rel))
    return sorted(names), "folder walk (git not available)"


if "--verify" in sys.argv:
    C = pd.read_csv(OUTFILE)
    bad = [r.path for r in C.itertuples() if not (HERE / r.path).exists() or sha256_file(HERE / r.path) != r.sha256]
    print(f"{len(C) - len(bad)} of {len(C)} files match artifact_checksums.csv")
    for b in bad[:30]:
        print("  DIFFERENT OR MISSING:", b)
    sys.exit(1 if bad else 0)

files, how = repo_files()
files = [f for f in files if f != OUTFILE.name]
rows = [{"path": f, "bytes": (HERE / f).stat().st_size, "sha256": sha256_file(HERE / f)} for f in files]
pd.DataFrame(rows).to_csv(OUTFILE, index=False)
print(f"Wrote artifact_checksums.csv: {len(rows)} files, {sum(r['bytes'] for r in rows) / 1e6:.1f} MB, listed by {how}, at {now()}")
fails = 0
fr = json.loads((HERE / "frozen_config.json").read_text())
b = [f for f, h in fr["file_sha256"].items() if sha256_file(HERE / f) != h]
print(("PASS" if not b else "FAIL") + f"  Week 5 frozen files unchanged ({len(fr['file_sha256'])} files)" + (f": {b}" if b else ""))
fails += bool(b)
pp = HERE / "personalization_protocol.json"
if pp.exists():
    P = json.loads(pp.read_text())
    pairs = [("support_query_manifest.csv", P["support_query"]["manifest_sha256"]), ("personalization_validation_search.csv", P["search_table_sha256"]),
             (P["adaptation"]["start_checkpoint"], P["adaptation"]["start_checkpoint_sha256"]), ("frozen_config.json", P["week5_frozen_config_sha256"])]
    b = [f for f, h in pairs if sha256_file(HERE / f) != h]
    print(("PASS" if not b else "FAIL") + f"  Week 6 frozen files unchanged ({len(pairs)} files)" + (f": {b}" if b else ""))
    fails += bool(b)
big = [r for r in rows if r["bytes"] > 50e6]
if big:
    print("NOTE  files over 50 MB (GitHub warns above 50 MB and refuses above 100 MB):", ", ".join(r["path"] for r in big))
print("Next: python week8_demo.py")
sys.exit(1 if fails else 0)
