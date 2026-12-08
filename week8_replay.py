"""Step 3: replay. Reload the saved scaler and the saved checkpoints, predict the frozen validation and test windows,
and compare with the saved Week 5 metrics and the saved predictions. No training happens here."""
import json
import sys
import numpy as np
import pandas as pd
import torch
from baseline_common import HERE, LABELS, evaluate, load_scaled, sha256_file
from fedavg_common import make_model, state_id
from week5_common import load_state, load_test
from week8_common import REPRO, load_tolerances, now, write_json

tol = load_tolerances()
started = now()
OUT = REPRO / "replay"
OUT.mkdir(parents=True, exist_ok=True)
lines, failed = [], []
def check(ok, text, detail=""):
    lines.append(f"{'PASS' if ok else 'FAIL'}  {text}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failed.append(text)
def info(text):
    lines.append(f"INFO  {text}")

frozen = json.loads((HERE / "frozen_config.json").read_text())
bad = [f for f, h in frozen["file_sha256"].items() if not (HERE / f).exists() or sha256_file(HERE / f) != h]
check(not bad, "every file listed in frozen_config.json is unchanged since the Week 5 freeze", ", ".join(bad) if bad else f"{len(frozen['file_sha256'])} files")
FC, FF = frozen["central"], frozen["federated"]
fed_name = f"FedAvg MLP (E={FF['candidate_local_epochs']})"
s_fed = load_state(HERE / "selected_fedavg.pt")
s_cen = load_state(HERE / "selected_central.pt")
check(state_id(s_fed) == state_id(load_state(HERE / FF["checkpoint"])), f"selected_fedavg.pt holds the same weights as {FF['checkpoint']}", f"checkpoint id {state_id(s_fed)}")
check(state_id(s_cen) == state_id(load_state(HERE / FC["checkpoint"])), f"selected_central.pt holds the same weights as {FC['checkpoint']}", f"checkpoint id {state_id(s_cen)}")
cand = [c for c in frozen.get("all_candidates", []) if int(c["candidate_local_epochs"]) == int(FF["candidate_local_epochs"])]
if cand and "best_checkpoint_id" in cand[0]:
    check(state_id(s_fed) == cand[0]["best_checkpoint_id"], "the FedAvg checkpoint ID matches the one recorded at the freeze", cand[0]["best_checkpoint_id"])


def predict(state, X):
    m = make_model()
    m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        return m(torch.from_numpy(np.ascontiguousarray(X))).argmax(1).numpy()


_, va = load_scaled()                                  # saved scaler, never refit
te = load_test("week8_replay.py")
models = {"Central MLP": s_cen, fed_name: s_fed}
saved = pd.read_csv(HERE / "main_results.csv")
saved_pu = pd.read_csv(HERE / "per_user_metrics.csv") if (HERE / "per_user_metrics.csv").exists() else None
cols = ["accuracy", "macro_f1_pooled", "macro_f1_user_mean"] + [f"recall_{l}" for l in LABELS]
preds, mrows, worst, worst_pu = {}, [], 0.0, 0.0
for split, pack in (("validation", va), ("test", te)):
    P = pd.DataFrame({"window_id": pack["ids"], "user": pack["users"], "y_true": pack["y"]})
    for name, st in models.items():
        p = predict(st, pack["X"])
        P["pred_central" if name == "Central MLP" else "pred_fedavg"] = p
        res, pu, _ = evaluate(pack["y"], p, pack["users"])
        row = saved[(saved.model == name) & (saved.split == split)]
        if len(row) != 1:
            check(False, f"main_results.csv has one row for {name}, {split}")
            continue
        row = row.iloc[0]
        check(int(row.n_eval_windows) == res["n_windows"] and int(row.n_eval_users) == res["n_users"], f"{name}, {split}: same windows and users as Week 5", f"{res['n_windows']} windows, {res['n_users']} users")
        d = {c: abs(float(res[c]) - float(row[c])) for c in cols}
        worst = max(worst, max(d.values()))
        mrows.append({"model": name, "split": split, **{f"replay_{c}": res[c] for c in cols}, **{f"saved_{c}": row[c] for c in cols},
                      "max_abs_diff": max(d.values())})
        if saved_pu is not None:
            sp = saved_pu[(saved_pu.model == name) & (saved_pu.split == split)].set_index("user").macro_f1
            rp = pu.set_index("user").macro_f1
            worst_pu = max(worst_pu, float((rp - sp.reindex(rp.index)).abs().max()))
    preds[split] = P
    P.to_csv(OUT / f"replay_predictions_{split}.csv", index=False)
check(worst <= tol["replay"]["metric_abs_tol"], "every replayed metric matches main_results.csv (accuracy, pooled and per-user macro F1, six recalls)", f"max difference {worst:.1e}")
if saved_pu is not None:
    check(worst_pu <= tol["replay"]["per_user_macro_f1_abs_tol"], "every replayed per-user macro F1 matches per_user_metrics.csv", f"max difference {worst_pu:.1e}")

# saved prediction files from earlier weeks
n_cmp = 0
q = HERE / "predictions_test_query.csv"
if q.exists():
    Q = pd.read_csv(q).merge(preds["test"][["window_id", "pred_fedavg"]], on="window_id", how="left")
    diff = int((Q.y_pred_baseline != Q.pred_fedavg).sum()); n_cmp += 1
    check(diff == 0 and Q.pred_fedavg.notna().all(), "FedAvg test predictions are identical to the saved Week 6 baseline predictions (test query windows)", f"{len(Q)} windows, {diff} differ")
q = HERE / "predictions_val_query.csv"
if q.exists():
    Q = pd.read_csv(q).merge(preds["validation"][["window_id", "pred_fedavg"]], on="window_id", how="left")
    diff = int((Q.pred_none != Q.pred_fedavg).sum()); n_cmp += 1
    check(diff == 0 and Q.pred_fedavg.notna().all(), "FedAvg validation predictions are identical to the saved Week 6 'none' predictions (validation query windows)", f"{len(Q)} windows, {diff} differ")
q = HERE / f"pred_mlp_lr{FC['lr']}.csv"
if q.exists():
    Q = pd.read_csv(q).merge(preds["validation"][["window_id", "pred_central"]], on="window_id", how="inner")
    agree = float((Q.y_pred == Q.pred_central).mean()) if len(Q) else float("nan")
    info(f"central validation predictions agree with the Week 3 file {q.name} on {agree:.4%} of {len(Q)} windows "
         "(that file was written by train_mlp.py; it matches only if it holds the selected epoch)")
if n_cmp == 0:
    info("no saved Week 6 prediction files found, so only metrics were compared")

outcome = "PASS" if not failed else "FAIL"
summary = {"started_at": started, "finished_at": now(), "tolerances_frozen_at": tol["frozen_at"], "outcome": outcome,
           "max_metric_abs_diff": worst, "max_per_user_abs_diff": worst_pu, "test_windows": int(len(preds["test"])),
           "validation_windows": int(len(preds["validation"])), "fedavg_checkpoint_id": state_id(s_fed),
           "central_checkpoint_id": state_id(s_cen), "checks": lines}
write_json(OUT / "replay_summary.json", summary)
pd.DataFrame(mrows).to_csv(OUT / "replay_metrics.csv", index=False)
(OUT / "replay_report.md").write_text("# Week 8 replay (saved checkpoints, no training)\n\n"
    f"Run {started}. Tolerances frozen {tol['frozen_at']}. Outcome: **{outcome}**.\n\n" + "\n".join(f"- {l}" for l in lines) +
    "\n\nPredictions saved in replay_predictions_validation.csv and replay_predictions_test.csv (one row per window).\n")
print("\n".join(lines))
print(f"\nREPLAY {outcome}. Outputs in reproduction/replay/")
print("Next: python week8_retrain.py" if not failed else "Send this output to Claude before going on.")
sys.exit(0 if not failed else 1)
