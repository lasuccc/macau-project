"""Step 3: choose the adaptation setting from VALIDATION results only and freeze the protocol.
Rule, written before any test query was scored: highest mean validation-user query macro F1.
A tie goes to no adaptation, then the smaller learning rate, then fewer epochs."""
import datetime
import json
import sys
import pandas as pd
from baseline_common import HERE, out, sha256_file
from week6_common import CFG6, load_start_checkpoint, verify_manifest

log = HERE / "test_access_log.txt"
if (HERE / "personalization_protocol.json").exists():
    sys.exit("Stop: the protocol is already frozen. Do not freeze again after seeing test results.")
if log.exists() and "week6_test.py" in log.read_text():
    sys.exit("Stop: week6_test.py already scored test users. The freeze must come first.")
verify_manifest()
T = pd.read_csv(HERE / "personalization_validation_search.csv")
tol = CFG6["tie_tolerance"]
best = T.mean_user_query_macro_f1.max()
tied = T[T.mean_user_query_macro_f1 >= best - tol].copy()
tied["_lr"] = tied.lr.fillna(-1.0)
tied = tied.sort_values(["epochs", "_lr"])          # epochs 0 (no adaptation) first, then fewer epochs, then smaller lr
win = tied.iloc[0]
_, ckpt_name, start_id = load_start_checkpoint()
frozen = json.loads((HERE / "frozen_config.json").read_text())
contract = json.loads(out("evaluation_contract.json").read_text())
proto = {
    "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "note": "Frozen from validation users only. No test query window had been scored at this point.",
    "support_query": {"support_fraction": CFG6["support_fraction"], "unit": "first fraction of each continuous segment in source time",
                      "boundary": "segment start + fraction x (last window end - first window start); windows that cross it are purged",
                      "extra_purge": "a query window that shares a raw sample row with a support window is purged",
                      "manifest_sha256": sha256_file(HERE / "support_query_manifest.csv")},
    "adaptation": {"optimizer": "SGD, no momentum, fresh for every user", "batch_size": 64, "loss": "cross-entropy",
                   "start": "a fresh copy of the same Week 5 FedAvg checkpoint for every user", "data": "that user's support windows only",
                   "preprocessing": "Week 3 training-only scaler, unchanged", "seed": CFG6["seed"],
                   "start_checkpoint": ckpt_name, "start_checkpoint_sha256": sha256_file(HERE / ckpt_name), "start_state_id": start_id},
    "candidates": CFG6["candidates"],
    "selection_rule": "highest mean validation-user query macro F1; tie goes to no adaptation, then smaller lr, then fewer epochs",
    "selected": {"candidate": win.candidate, "lr": None if pd.isna(win.lr) else float(win.lr), "epochs": int(win.epochs),
                 "mean_validation_query_macro_f1": float(win.mean_user_query_macro_f1)},
    "search_table_sha256": sha256_file(HERE / "personalization_validation_search.csv"),
    "scaler_sha256": sha256_file(out("scaler.json")),
    "data_hashes": {k: contract[k] for k in ["train_window_hash", "val_window_hash", "test_window_id_hash"]},
    "week5_frozen_config_sha256": sha256_file(HERE / "frozen_config.json")}
(HERE / "personalization_protocol.json").write_text(json.dumps(proto, indent=2))
print(T[["candidate", "mean_user_query_macro_f1", "mean_change_vs_none", "users_improved", "users_worse"]].round(4).to_string(index=False))
print(f"\nFrozen. Selected: {win.candidate} (mean validation-user query macro F1 {win.mean_user_query_macro_f1:.4f}).")
print("No test query window has been scored. Next: python week6_test.py")
