"""Step 4: independent training rerun. Makes a clean copy of the documented code and inputs in reproduction/<name>/,
reruns the Week 5 FedAvg candidates there from the saved initial state, seed, splits and settings (your own week5_candidates.py),
applies the original selection rule, scores once on test, then compares everything with the original Week 5 run.
Usage: python week8_retrain.py            (copy in reproduction/clean_run)
       python week8_retrain.py --name fresh_env   (for example, when run from a second, freshly built environment)"""
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from baseline_common import HERE, sha256_file
from fedavg_common import max_abs_diff, state_id
from week5_common import load_state
from week8_common import CFG8, REPRO, file_git_state, load_tolerances, now, write_json

name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "clean_run"
tol = load_tolerances()
if not (REPRO / "replay" / "replay_summary.json").exists():
    sys.exit("Run python week8_replay.py first. The retrain compares its test predictions with the replay.")
DEST = REPRO / name
if DEST.exists():
    sys.exit(f"Stop: reproduction/{name} already exists. To keep the old run and start again: mv reproduction/{name} reproduction/{name}_old")
started = now()
DEST.mkdir(parents=True)
frozen = json.loads((HERE / "frozen_config.json").read_text())
W5 = json.loads((HERE / "week5_config.json").read_text())

# 1. clean copy: only the documented code and inputs. No outputs, no notebooks, no cached files.
copied = []
extra = [f for f in [f"features_{json.loads((HERE / 'preprocessing_config.json').read_text())['cohort']['device']}.parquet"] if (HERE / f).exists()]
for f in CFG8["clean_code"] + ["week8_clean_eval.py"] + CFG8["clean_inputs"] + extra:
    src = HERE / f
    if not src.exists():
        shutil.rmtree(DEST)
        sys.exit(f"Stop: {f} is listed in week8_config.json but is not in the project folder.")
    shutil.copy2(src, DEST / f)
    assert sha256_file(DEST / f) == sha256_file(src)
    copied.append({"file": f, "sha256": sha256_file(src), "git": file_git_state(f) if f.endswith(".py") else ""})
(DEST / ".gitignore").write_text("*.csv.gz\n*.parquet\n__pycache__/\n")
print(f"Clean copy: {len(copied)} files in reproduction/{name}/ (code and inputs only; checksums match the originals)")
changed = [c["file"] for c in copied if c["git"].startswith("CHANGED")]
if changed:
    print("WARNING: these code files differ from their last commit:", ", ".join(changed))

# 2. run in fresh processes inside the copy (python -E ignores PYTHON* variables, so nothing leaks in)
env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
log = open(DEST / "retrain_log.txt", "w")
def run(script):
    log.write(f"\n===== {now()}  python -E {script}  (folder reproduction/{name})\n"); log.flush()
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-E", script], cwd=DEST, env=env, capture_output=True, text=True)
    log.write(r.stdout + r.stderr + f"\n===== exit code {r.returncode}, {time.perf_counter() - t0:.1f} s\n"); log.flush()
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-2500:])
        hint = ("A file the code needs is not in the clean copy. Add its name to clean_inputs in week8_config.json, "
                f"then: mv reproduction/{name} reproduction/{name}_failed and run again.") if "No such file" in r.stderr or "FileNotFoundError" in r.stderr else "Send this output to Claude."
        sys.exit(f"\nThe clean-copy run of {script} failed. {hint}")
    print("\n".join(l for l in r.stdout.strip().splitlines() if "week5_freeze.py" not in l).strip())
    return time.perf_counter() - t0
print(f"\nRetraining both Week 5 candidates in the clean copy (about 15 to 30 seconds)...")
t_train = run("week5_candidates.py")
print("\nApplying the original selection rule and scoring once on test...")
run("week8_clean_eval.py")
log.close()
last = (DEST / "test_access_log.txt").read_text().strip().splitlines()[-1]
with open(HERE / "test_access_log.txt", "a") as f:
    f.write(f"{last.split()[0]}  week8_retrain.py (clean copy reproduction/{name})  {' '.join(last.split()[2:])}\n")

# 3. compare with the original run
res = {"exact": {}, "tol": {}}
hist_rows, first_div = [], {}
float_cols = ["train_loss", "val_loss", "val_accuracy", "val_macro_f1", "val_macro_f1_user_mean"]
exact_cols = ["seed", "local_epochs", "lr", "selected_clients", "client_counts", "optimizer_steps_round", "optimizer_steps_cum", "examples_round", "examples_cum"]
max_val_diff, clients_same, ids_same, meta_same, rt = 0.0, True, True, True, {}
for E in W5["candidate_local_epochs"]:
    A = pd.read_csv(HERE / f"candidate_E{E}_history.csv"); B = pd.read_csv(DEST / f"candidate_E{E}_history.csv")
    assert list(A["round"]) == list(B["round"]), f"E={E}: different number of rounds"
    for c in exact_cols:
        if c in A and c in B and not (A[c].astype(str) == B[c].astype(str)).all():
            meta_same = False                       # seed, epochs, lr, clients, counts, steps or examples differ
    same_id = A.checkpoint_id == B.checkpoint_id
    ids_same &= bool(same_id.all())
    first_div[E] = None if same_id.all() else int(A["round"][~same_id].iloc[0])
    clients_same &= bool((A.selected_clients == B.selected_clients).all())
    max_val_diff = max(max_val_diff, float((A.val_macro_f1 - B.val_macro_f1).abs().max()))
    rt[E] = {"original_s": float(A.round_time_s.sum()), "rerun_s": float(B.round_time_s.sum())}
    for i in range(len(A)):
        hist_rows.append({"local_epochs": E, "round": int(A["round"][i]), "checkpoint_id_original": A.checkpoint_id[i], "checkpoint_id_rerun": B.checkpoint_id[i],
                          "same_checkpoint": bool(same_id[i]), "same_clients": A.selected_clients[i] == B.selected_clients[i],
                          **{f"{c}_abs_diff": abs(float(A[c][i]) - float(B[c][i])) for c in float_cols}})
pd.DataFrame(hist_rows).to_csv(DEST / "retrain_comparison_history.csv", index=False)
SA = pd.read_csv(HERE / "candidates_validation_summary.csv"); SB = pd.read_csv(DEST / "candidates_validation_summary.csv")
sel_new = json.loads((DEST / "retrain_selection.json").read_text())["federated"]
FF = frozen["federated"]
same_cand = int(sel_new["candidate_local_epochs"]) == int(FF["candidate_local_epochs"])
same_round = int(sel_new["selected_round"]) == int(FF["selected_round"])
s_old = load_state(HERE / FF["checkpoint"]); s_new = load_state(DEST / sel_new["checkpoint"])
wdiff = max_abs_diff(s_old, s_new) if same_cand else float("inf")
main = pd.read_csv(HERE / "main_results.csv")
fed_name = f"FedAvg MLP (E={FF['candidate_local_epochs']})"
o_test = main[(main.model == fed_name) & (main.split == "test")].iloc[0]
n_test = pd.read_csv(DEST / "retrain_metrics.csv").set_index("split").loc["test"]
test_diff = abs(float(n_test.macro_f1_pooled) - float(o_test.macro_f1_pooled))
RP = pd.read_csv(REPRO / "replay" / "replay_predictions_test.csv")[["window_id", "pred_fedavg"]]
NP = pd.read_csv(DEST / "retrain_test_predictions.csv").merge(RP, on="window_id", how="left")
agree = float((NP.y_pred == NP.pred_fedavg).mean())
T = tol["retrain"]["within_tolerance"]
exact = ids_same and meta_same and clients_same and same_cand and same_round and wdiff == 0.0
within = (clients_same and same_cand and (same_round or abs(sel_new["val_macro_f1"] - FF["val_macro_f1"]) <= 0.002)
          and max_val_diff <= T["round_val_macro_f1_max_abs_diff"] and test_diff <= T["test_macro_f1_pooled_abs_diff"]
          and agree >= T["test_prediction_agreement_min"])
outcome = "EXACT" if exact else "WITHIN TOLERANCE" if within else "NOT REPRODUCED"
summary = {"name": name, "started_at": started, "finished_at": now(), "tolerances_frozen_at": tol["frozen_at"], "outcome": outcome,
           "copied_files": copied, "all_checkpoint_ids_identical": ids_same, "run_settings_identical": meta_same, "client_selection_identical": clients_same,
           "first_divergent_round": first_div, "max_round_val_macro_f1_abs_diff": max_val_diff,
           "original_selection": {"local_epochs": FF["candidate_local_epochs"], "round": FF["selected_round"], "val_macro_f1": FF["val_macro_f1"], "checkpoint_id": state_id(s_old)},
           "rerun_selection": {"local_epochs": sel_new["candidate_local_epochs"], "round": sel_new["selected_round"], "val_macro_f1": sel_new["val_macro_f1"], "checkpoint_id": sel_new["checkpoint_id"]},
           "selected_weights_max_abs_diff": wdiff, "test_macro_f1_pooled_original": float(o_test.macro_f1_pooled),
           "test_macro_f1_pooled_rerun": float(n_test.macro_f1_pooled), "test_accuracy_original": float(o_test.accuracy),
           "test_accuracy_rerun": float(n_test.accuracy), "test_prediction_agreement_with_replay": agree, "runtime": rt,
           "training_wall_time_s": t_train}
write_json(DEST / "retrain_summary.json", summary)
L = ["# Week 8 independent training rerun", "",
     f"Run {started} in reproduction/{name}/ (a clean copy of the documented code and inputs). Tolerances frozen {tol['frozen_at']}.", "",
     f"**Outcome: {outcome}**", "",
     "| Item | Original (Week 5) | Rerun (Week 8) |", "|---|---|---|",
     f"| Selected candidate | E={FF['candidate_local_epochs']} | E={sel_new['candidate_local_epochs']} |",
     f"| Selected round | {FF['selected_round']} | {sel_new['selected_round']} |",
     f"| Best validation macro F1 | {FF['val_macro_f1']:.6f} | {sel_new['val_macro_f1']:.6f} |",
     f"| Selected checkpoint ID | {state_id(s_old)} | {sel_new['checkpoint_id']} |",
     f"| Test macro F1 (pooled) | {float(o_test.macro_f1_pooled):.6f} | {float(n_test.macro_f1_pooled):.6f} |",
     f"| Test accuracy | {float(o_test.accuracy):.6f} | {float(n_test.accuracy):.6f} |"]
L += [f"| Training time, E={E} (not compared) | {v['original_s']:.1f} s | {v['rerun_s']:.1f} s |" for E, v in rt.items()]
L += ["", f"- Checkpoint IDs identical in every round of every candidate: {'yes' if ids_same else 'no'}" +
      ("" if ids_same else " (first different round: " + ", ".join(f"E={k}: round {v}" for k, v in first_div.items() if v) + ")"),
      f"- Client selection identical in every round: {'yes' if clients_same else 'no'}",
      f"- Largest per-round validation macro F1 difference: {max_val_diff:.1e}",
      f"- Largest weight difference in the selected checkpoint: {wdiff:.1e}",
      f"- Test predictions agreeing with the replay: {agree:.4%} of {len(NP)} windows",
      "", "Per-round comparison: retrain_comparison_history.csv. Full console output: retrain_log.txt."]
(DEST / "retrain_report.md").write_text("\n".join(L) + "\n")
print("\n" + "\n".join(L[6:]))
print(f"\nRETRAIN {outcome}. Outputs in reproduction/{name}/")
print("Next: python week8_index.py" if outcome != "NOT REPRODUCED" else "Send this output to Claude. The plan asks you to investigate differences.")
