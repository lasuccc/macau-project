"""Step 4: adapt each TEST user from the frozen start checkpoint using that user's support windows only,
then score before and after on the same untouched query windows."""
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from baseline_common import HERE, LABELS, SEED, evaluate, load_scaled, out, sha256_file
from week6_common import CANDS, CFG6, adapt, f1_acc, load_start_checkpoint, load_test, predict, split_by_user, verify_manifest
from fedavg_common import state_id

if not (HERE / "personalization_protocol.json").exists():
    sys.exit("Blocked: freeze the protocol first (python week6_freeze.py). Test scoring comes after the freeze.")
proto = json.loads((HERE / "personalization_protocol.json").read_text())
R = verify_manifest()
assert sha256_file(HERE / "support_query_manifest.csv") == proto["support_query"]["manifest_sha256"], "manifest differs from the frozen protocol"
assert sha256_file(HERE / "personalization_validation_search.csv") == proto["search_table_sha256"], "search table changed after the freeze"
state0, ckpt_name, start_id = load_start_checkpoint()
assert start_id == proto["adaptation"]["start_state_id"], "start checkpoint differs from the frozen protocol"
sel = next(c for c in CANDS if c["id"] == proto["selected"]["candidate"])
none = next(c for c in CANDS if c["epochs"] == 0)
role_map = dict(zip(R.window_id, R.role))
te = load_test("week6_test.py")
sets = split_by_user(te, role_map)
users = sorted(sets)
print(f"{len(users)} test users; selected setting {sel['id']}; start checkpoint id {start_id}")
(HERE / "adapted_checkpoints_test").mkdir(exist_ok=True)
rows, log, pred_rows = [], [], []
for u in users:
    s, q = sets[u]["sup"], sets[u]["qry"]
    assert set(q["ids"]).isdisjoint(set(s["ids"]))
    base_state, _, _ = adapt(state0, s["X"], s["y"], u, none)            # the unchanged global model
    t0 = time.perf_counter()
    st, loss, steps = adapt(state0, s["X"], s["y"], u, sel)               # support windows only
    dt = time.perf_counter() - t0
    pb, pa = predict(base_state, q["X"]), predict(st, q["X"])             # the same query windows, before and after
    fb, ab = f1_acc(q["y"], pb); fa, aa = f1_acc(q["y"], pa)
    sup_cls = [LABELS[k] for k in range(6) if (s["y"] == k).any()]
    rows.append({"user": u, "n_support": len(s["y"]), "support_minutes": len(s["y"]) * 5 / 60, "n_query": len(q["y"]),
                 "n_purged": sets[u]["n_purged"], "support_classes_present": len(sup_cls),
                 "missing_support_classes": ";".join(l for l in LABELS if l not in sup_cls),
                 "baseline_macro_f1": fb, "adapted_macro_f1": fa, "change": fa - fb,
                 "baseline_accuracy": ab, "adapted_accuracy": aa, "accuracy_change": aa - ab,
                 "candidate": sel["id"], "start_state_id": start_id, "end_state_id": state_id(st)})
    log.append({"split": "test", "user": u, "candidate": sel["id"], "lr": sel["lr"], "epochs": sel["epochs"], "n_support": len(s["y"]),
                "n_query": len(q["y"]), "optimizer_steps": steps, "start_state_id": start_id, "end_state_id": state_id(st),
                "train_loss": loss, "seconds": round(dt, 4)})
    torch.save({"state_dict": st, "user": u, "candidate": sel["id"], "start_state_id": start_id, "end_state_id": state_id(st)},
               HERE / "adapted_checkpoints_test" / f"user{u}.pt")
    pred_rows.append(pd.DataFrame({"window_id": q["ids"], "user": u, "y_true": q["y"], "y_pred_baseline": pb, "y_pred_adapted": pa}))
P = pd.concat(pred_rows, ignore_index=True)
P.to_csv(HERE / "predictions_test_query.csv", index=False)
RT = pd.DataFrame(rows)
RT.to_csv(HERE / "personalization_test_results.csv", index=False)
pd.DataFrame(log).to_csv(HERE / "personalization_test_adaptation_log.csv", index=False)

ch = RT.change.to_numpy()
rng = np.random.default_rng(SEED)
boots = np.array([ch[rng.integers(0, len(ch), len(ch))].mean() for _ in range(CFG6["bootstrap_resamples"])])
rb, _, _ = evaluate(P.y_true, P.y_pred_baseline, P.user); ra, _, _ = evaluate(P.y_true, P.y_pred_adapted, P.user)
summary = {"n_users": len(RT), "selected_candidate": sel["id"], "mean_baseline_macro_f1": RT.baseline_macro_f1.mean(),
           "mean_adapted_macro_f1": RT.adapted_macro_f1.mean(), "mean_user_change": ch.mean(), "median_user_change": float(np.median(ch)),
           "sd_user_change": ch.std(ddof=1) if len(ch) > 1 else 0.0, "users_improved": int((ch > 1e-12).sum()),
           "users_worse": int((ch < -1e-12).sum()), "users_tied": int((np.abs(ch) <= 1e-12).sum()),
           "bootstrap_ci95_low": float(np.percentile(boots, 2.5)), "bootstrap_ci95_high": float(np.percentile(boots, 97.5)),
           "bootstrap_resamples": CFG6["bootstrap_resamples"], "bootstrap_seed": SEED,
           "pooled_query_macro_f1_baseline": rb["macro_f1_pooled"], "pooled_query_macro_f1_adapted": ra["macro_f1_pooled"],
           "total_query_windows": int(RT.n_query.sum()), "total_support_windows": int(RT.n_support.sum()),
           "mean_support_minutes_per_user": RT.support_minutes.mean()}
pd.DataFrame([summary]).to_csv(HERE / "personalization_test_summary.csv", index=False)
pd.DataFrame({"activity": LABELS, "recall_baseline": [rb[f"recall_{l}"] for l in LABELS], "recall_adapted": [ra[f"recall_{l}"] for l in LABELS],
              "recall_change": [ra[f"recall_{l}"] - rb[f"recall_{l}"] for l in LABELS],
              "query_windows": [int((P.y_true == i).sum()) for i in range(6)]}).to_csv(HERE / "personalization_per_class_recall_test.csv", index=False)

blue, orange, grey = "#0072B2", "#D55E00", "#999999"
order = RT.sort_values("change").reset_index(drop=True)
cols = [blue if c > 1e-12 else orange if c < -1e-12 else grey for c in order.change]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
axs[0].bar(range(len(order)), order.change, color=cols)
axs[0].axhline(0, color="black", linewidth=0.8)
axs[0].axhline(ch.mean(), color="black", linestyle="--", linewidth=1, label=f"mean change {ch.mean():+.4f}")
axs[0].set_xticks(range(len(order))); axs[0].set_xticklabels(order.user, rotation=90); axs[0].set_xlabel("test user")
axs[0].set_ylabel("query macro F1: adapted minus baseline"); axs[0].set_title(f"Change per test user ({summary['users_improved']} up, {summary['users_worse']} down)", fontsize=10)
axs[0].legend(fontsize=8)
for _, r in RT.iterrows():
    axs[1].plot([0, 1], [r.baseline_macro_f1, r.adapted_macro_f1], color=blue if r.change > 1e-12 else orange if r.change < -1e-12 else grey, marker="o", linewidth=1.2)
axs[1].set_xticks([0, 1]); axs[1].set_xticklabels(["global model\n(before)", f"adapted\n({sel['id']})"]); axs[1].set_ylabel("query macro F1")
axs[1].set_title("Each line is one test user", fontsize=10)
fig.tight_layout(); fig.savefig(HERE / "personalization_change_plot.png", dpi=150); plt.close(fig)

print(RT[["user", "n_support", "n_query", "baseline_macro_f1", "adapted_macro_f1", "change"]].round(4).to_string(index=False))
print(f"\nMean baseline {summary['mean_baseline_macro_f1']:.4f}, mean adapted {summary['mean_adapted_macro_f1']:.4f}, "
      f"mean change {summary['mean_user_change']:+.4f} (bootstrap 95% interval {summary['bootstrap_ci95_low']:+.4f} to {summary['bootstrap_ci95_high']:+.4f})")
print(f"Users improved {summary['users_improved']}, worse {summary['users_worse']}, tied {summary['users_tied']}")
print("These are query-only scores. Do not compare them with the Week 5 whole-test scores.")
print("Next: python week6_checks.py")
