"""Step 2: try the four adaptation candidates on VALIDATION users only. Test users are not loaded here."""
import time
import numpy as np
import pandas as pd
import torch
from baseline_common import HERE, LABELS, load_scaled
from week6_common import CANDS, adapt, f1_acc, load_start_checkpoint, predict, split_by_user, verify_manifest
from fedavg_common import state_id

R = verify_manifest()
role_map = dict(zip(R.window_id, R.role))
_, va = load_scaled()
state0, ckpt_name, start_id = load_start_checkpoint()
sets = split_by_user(va, role_map)
users = sorted(sets)
print(f"start checkpoint {ckpt_name} (id {start_id}); {len(users)} validation users; candidates: {[c['id'] for c in CANDS]}")
(HERE / "adapted_checkpoints_val").mkdir(exist_ok=True)
ids_q = np.concatenate([sets[u]["qry"]["ids"] for u in users])
y_q = np.concatenate([sets[u]["qry"]["y"] for u in users])
u_q = np.concatenate([[u] * len(sets[u]["qry"]["y"]) for u in users])
preds = {"window_id": ids_q, "user": u_q, "y_true": y_q}
per_user, log = [], []
for c in CANDS:
    pc = []
    for u in users:
        s, q = sets[u]["sup"], sets[u]["qry"]
        t0 = time.perf_counter()
        st, loss, steps = adapt(state0, s["X"], s["y"], u, c)
        dt = time.perf_counter() - t0
        p = predict(st, q["X"])
        pc.append(p)
        f1, acc = f1_acc(q["y"], p)
        absent = ";".join(LABELS[k] for k in range(6) if not (q["y"] == k).any())
        per_user.append({"candidate": c["id"], "user": u, "n_support": len(s["y"]), "n_query": len(q["y"]), "macro_f1": f1,
                         "accuracy": acc, "absent_query_classes": absent})
        log.append({"split": "val", "user": u, "candidate": c["id"], "lr": c["lr"], "epochs": c["epochs"], "n_support": len(s["y"]),
                    "n_query": len(q["y"]), "optimizer_steps": steps, "start_state_id": start_id, "end_state_id": state_id(st),
                    "train_loss": loss, "seconds": round(dt, 4)})
        torch.save({"state_dict": st, "user": u, "candidate": c["id"], "start_state_id": start_id, "end_state_id": state_id(st)},
                   HERE / "adapted_checkpoints_val" / f"{c['id']}_user{u}.pt")
    preds[f"pred_{c['id']}"] = np.concatenate(pc)
P = pd.DataFrame(preds)
P.to_csv(HERE / "predictions_val_query.csv", index=False)
PU = pd.DataFrame(per_user)
PU.to_csv(HERE / "personalization_validation_per_user.csv", index=False)
pd.DataFrame(log).to_csv(HERE / "personalization_validation_adaptation_log.csv", index=False)
base = PU[PU.candidate == "none"].set_index("user").macro_f1
rows = []
for c in CANDS:
    d = PU[PU.candidate == c["id"]].set_index("user")
    ch = d.macro_f1 - base
    from baseline_common import macro_f1
    pooled = float(macro_f1(y_q, P[f"pred_{c['id']}"].to_numpy()))
    lg = pd.DataFrame(log); lg = lg[lg.candidate == c["id"]]
    rows.append({"candidate": c["id"], "lr": c["lr"], "epochs": c["epochs"], "n_users": len(d),
                 "mean_user_query_macro_f1": d.macro_f1.mean(), "std_user_query_macro_f1": d.macro_f1.std(), "min_user": d.macro_f1.min(),
                 "max_user": d.macro_f1.max(), "mean_change_vs_none": ch.mean(), "users_improved": int((ch > 1e-12).sum()),
                 "users_worse": int((ch < -1e-12).sum()), "users_tied": int((ch.abs() <= 1e-12).sum()),
                 "pooled_query_macro_f1": pooled, "mean_optimizer_steps": lg.optimizer_steps.mean(), "mean_support_windows": d.n_support.mean(),
                 "total_query_windows": int(d.n_query.sum()), "start_state_id": start_id})
T = pd.DataFrame(rows)
T.to_csv(HERE / "personalization_validation_search.csv", index=False)
print(T[["candidate", "mean_user_query_macro_f1", "mean_change_vs_none", "users_improved", "users_worse", "mean_optimizer_steps"]].round(4).to_string(index=False))
print("\nNext: python week6_freeze.py")
