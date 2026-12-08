"""Step 10: the Week 8 acceptance checks, recomputed from the saved files. Writes week8_checks.txt."""
import json
import re
import sys
import pandas as pd
from baseline_common import HERE, sha256_file
from week8_common import REPRO, git

lines, failed = [], []
def check(ok, text, detail=""):
    lines.append(f"{'PASS' if ok else 'FAIL'}  {text}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failed.append(text)
def info(text):
    lines.append(f"INFO  {text}")
def exists(*names):
    return [n for n in names if not (HERE / n).exists()]

# 1. environment and execution order
m = exists("environment_record.json", "environment_record.md", "environment_pinned.yml", "REPRODUCE.md")
check(not m, "environment record, pinned environment and REPRODUCE.md exist", ", ".join(m))
m = exists("environment_full.yml", "pip_freeze.txt")
if m:
    info(f"full environment export or pip freeze not saved (missing: {', '.join(m)})")
else:
    check(True, "full environment export and pip freeze saved")
if (HERE / "REPRODUCE.md").exists():
    named = sorted(set(re.findall(r"`([A-Za-z0-9_]+\.py)`", (HERE / "REPRODUCE.md").read_text())))
    miss = [n for n in named if not (HERE / n).exists()]
    check(not miss, "every script named in REPRODUCE.md exists in the folder", ", ".join(miss) if miss else f"{len(named)} scripts")
hits, mac, win = [], "/" + "Users" + "/", "C:" + "\\" + "Users"
for p in list(HERE.glob("*.py")) + list(HERE.glob("*.json")):
    for i, l in enumerate(p.read_text(errors="ignore").splitlines(), 1):
        if mac in l or win in l:
            hits.append(f"{p.name}:{i}")
check(not hits, "no machine-specific paths in the code or configuration files", ", ".join(hits[:8]))
if (HERE / "environment_full.yml").exists():
    check("prefix:" not in (HERE / "environment_full.yml").read_text(), "environment_full.yml has no machine-specific 'prefix:' line")

# 2. tolerances before comparisons
tol = json.loads((REPRO / "reproduction_tolerances.json").read_text())
rp = json.loads((REPRO / "replay" / "replay_summary.json").read_text())
rt = json.loads((REPRO / "clean_run" / "retrain_summary.json").read_text())
check(tol["frozen_at"] <= rp["started_at"] and tol["frozen_at"] <= rt["started_at"], "tolerances were written before the replay and the retrain started",
      f"tolerances {tol['frozen_at']}, replay {rp['started_at']}, retrain {rt['started_at']}")

# 3. replay
check(rp["outcome"] == "PASS", "replayed predictions and metrics match the saved result", f"max metric difference {rp['max_metric_abs_diff']:.1e}")
m = exists("reproduction/replay/replay_predictions_test.csv", "reproduction/replay/replay_predictions_validation.csv", "reproduction/replay/replay_report.md")
check(not m, "replay predictions and report are saved", ", ".join(m))

# 4. independent retrain
check(rt["outcome"] in ("EXACT", "WITHIN TOLERANCE"), "the independent training rerun reproduced the selected FedAvg result", rt["outcome"])
check(rt["rerun_selection"]["local_epochs"] == rt["original_selection"]["local_epochs"] and rt["rerun_selection"]["round"] == rt["original_selection"]["round"],
      "the original validation rule picked the same candidate and round again",
      f"E={rt['rerun_selection']['local_epochs']}, round {rt['rerun_selection']['round']}")
bad = [c["file"] for c in rt["copied_files"] if (HERE / c["file"]).exists() and sha256_file(HERE / c["file"]) != c["sha256"]]
check(not bad, "the clean copy used the same code and inputs as the project folder (checksums)", ", ".join(bad) if bad else f"{len(rt['copied_files'])} files")
changed = [c["file"] for c in rt["copied_files"] if c.get("git", "").startswith("CHANGED")]
check(not changed, "code files used by the rerun were unchanged since their last commit", ", ".join(changed))
m = exists("reproduction/clean_run/retrain_log.txt", "reproduction/clean_run/retrain_report.md", "reproduction/clean_run/retrain_test_predictions.csv",
           "reproduction/clean_run/retrain_comparison_history.csv")
check(not m, "retrain log, report, predictions and per-round comparison are saved separately", ", ".join(m))
log = (HERE / "test_access_log.txt").read_text()
check("week8_retrain.py" in log and "week8_replay.py" in log, "the Week 8 test accesses are recorded in test_access_log.txt")

# 5. every result has a saved source run
if (HERE / "result_to_run_index.csv").exists():
    I = pd.read_csv(HERE / "result_to_run_index.csv")
    check(bool(I.all_files_present.all()), "every result in the index points to files that exist", ", ".join(I.result[~I.all_files_present]) or f"{len(I)} results")
else:
    check(False, "result_to_run_index.csv exists")

# 6. checksums
if (HERE / "artifact_checksums.csv").exists():
    C = pd.read_csv(HERE / "artifact_checksums.csv")
    bad = [r.path for r in C.itertuples() if not (HERE / r.path).exists() or sha256_file(HERE / r.path) != r.sha256]
    check(not bad, "every file matches artifact_checksums.csv", (", ".join(bad[:6]) + (" ... rerun python week8_checksums.py" if bad else "")) if bad else f"{len(C)} files")
    listed = set(C.path)
    need = ["final_report.md", "result_to_run_index.md", "REPRODUCE.md", "frozen_config.json", "selected_fedavg.pt", "main_results.csv"]
    miss = [n for n in need if n not in listed]
    check(not miss, "the key files are in artifact_checksums.csv", ", ".join(miss) + " (run week8_checksums.py after the other steps)" if miss else "")
else:
    check(False, "artifact_checksums.csv exists")

# 7. report honesty
if (HERE / "final_report.md").exists():
    t = (HERE / "final_report.md").read_text()
    check("___" not in t, "no blanks left in final_report.md")
    check("\u2014" not in t, "no em dashes in final_report.md")
    check("independently retrained" in t.lower() and "replayed only" in t.lower(), "the report says which result was retrained and which were only replayed")
    check("omitted" in t.lower() and "29.2%" in t, "the omitted phone and watch comparison is labeled, with its reason")
else:
    check(False, "final_report.md exists")

# 8. demo and data
d = HERE / "demo_output.txt"
check(d.exists() and "End of demo" in d.read_text() and "Same as the saved run: YES" in d.read_text(),
      "the offline demo ran to the end and its live FedAvg round matched the saved run")
check((HERE / "data_licence_note.md").exists(), "dataset licence note exists")
ok, out = git("ls-files")
if ok:
    tracked = out.splitlines()
    raw = [f for f in tracked if f.startswith("data/") or f.endswith(".zip")]
    check(not raw, "no raw data or zip files are tracked by git", ", ".join(raw[:5]))
else:
    info("git not available here, so tracked files were not checked")

(HERE / "week8_checks.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nALL CHECKS PASSED" if not failed else f"\n{len(failed)} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
