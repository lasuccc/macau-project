"""Runs INSIDE the clean copy (reproduction/<name>/), after week5_candidates.py has retrained there.
Applies the original Week 5 selection rule to this copy's validation results only, freezes the choice,
then scores the chosen checkpoint once on the test windows."""
import datetime
import json
import numpy as np
import pandas as pd
import torch
from baseline_common import HERE, LABELS, evaluate, load_scaled
from fedavg_common import make_model, state_id
from week5_common import load_state, load_test

S = pd.read_csv(HERE / "candidates_validation_summary.csv")
best = S.best_val_macro_f1.max()
win = S[S.best_val_macro_f1 >= best - 1e-12].sort_values("candidate_local_epochs").iloc[0]   # tie goes to fewer local epochs
E, rnd = int(win.candidate_local_epochs), int(win.best_round)
ck = f"candidate_E{E}_best.pt"
state = load_state(HERE / ck)
sel = {"frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
       "note": "Clean-copy freeze from this copy's validation results only, before its test scoring.",
       "selection_rule": "highest best-round validation macro F1; tie goes to fewer local epochs; best round = highest validation macro F1, tie keeps the earlier round",
       "federated": {"candidate_local_epochs": E, "checkpoint": ck, "selected_round": rnd, "val_macro_f1": float(win.best_val_macro_f1),
                     "checkpoint_id": state_id(state)}}
(HERE / "retrain_selection.json").write_text(json.dumps(sel, indent=2))
(HERE / "frozen_config.json").write_text(json.dumps(sel, indent=2))      # unlocks load_test in this copy only
print(f"clean copy selected E={E}, round {rnd}, validation macro F1 {win.best_val_macro_f1:.4f}, checkpoint {state_id(state)}")

m = make_model(); m.load_state_dict(state); m.eval()
def predict(X):
    with torch.no_grad():
        return m(torch.from_numpy(np.ascontiguousarray(X))).argmax(1).numpy()
_, va = load_scaled()
te = load_test("week8_clean_eval.py")
rows = []
for split, pack in (("validation", va), ("test", te)):
    p = predict(pack["X"])
    res, pu, _ = evaluate(pack["y"], p, pack["users"])
    rows.append({"split": split, **{k: res[k] for k in ["n_windows", "n_users", "accuracy", "macro_f1_pooled", "macro_f1_user_mean"]},
                 **{f"recall_{l}": res[f"recall_{l}"] for l in LABELS}})
    if split == "validation":
        assert abs(res["macro_f1_pooled"] - win.best_val_macro_f1) < 1e-9, "the selected checkpoint does not reproduce its own validation score"
    else:
        pd.DataFrame({"window_id": pack["ids"], "user": pack["users"], "y_true": pack["y"], "y_pred": p}).to_csv(HERE / "retrain_test_predictions.csv", index=False)
        pu.to_csv(HERE / "retrain_per_user_test.csv", index=False)
pd.DataFrame(rows).to_csv(HERE / "retrain_metrics.csv", index=False)
print(pd.DataFrame(rows)[["split", "n_windows", "accuracy", "macro_f1_pooled", "macro_f1_user_mean"]].round(4).to_string(index=False))
