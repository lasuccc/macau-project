"""Step 5: the acceptance checks, recomputed from the saved files. Writes week6_checks.txt."""
import datetime
import json
import sys
import numpy as np
import pandas as pd
from baseline_common import HERE, LABELS, N_CLASSES, SEED, load_scaled, macro_f1, out, sha256_file
from fedavg_common import state_id
from week6_common import CANDS, CFG6, adapt, load_start_checkpoint, split_by_user, verify_manifest

lines, failed = [], []
def check(ok, text, detail=""):
    lines.append(f"{'PASS' if ok else 'FAIL'}  {text}" + (f"  ({detail})" if detail else ""))
    if not ok: failed.append(text)

proto = json.loads((HERE / "personalization_protocol.json").read_text())
R = verify_manifest()
tol = CFG6["time_tolerance_s"]
state0, ckpt_name, start_id = load_start_checkpoint()

# 1. no raw-sample overlap across support and query
t_ok = r_ok = True
for _, d in R.groupby(["file", "segment"]):
    s, q = d[d.role == "support"], d[d.role == "query"]
    if len(s) and len(q):
        t_ok &= s.end_time.max() <= q.start_time.min() + tol
        r_ok &= s.raw_row_end.max() < q.raw_row_start.min()
check(bool(t_ok) and bool(r_ok), "no raw-sample overlap between support and query (source times and raw rows, every segment)")
check(sha256_file(HERE / "support_query_manifest.csv") == proto["support_query"]["manifest_sha256"], "the manifest is the one that was frozen")

# 2. same initial checkpoint for every user
logs = pd.concat([pd.read_csv(HERE / "personalization_validation_adaptation_log.csv"), pd.read_csv(HERE / "personalization_test_adaptation_log.csv")])
check(set(logs.start_state_id) == {start_id} == {proto["adaptation"]["start_state_id"]}, "every user (validation and test, every candidate) started from the same global checkpoint", f"id {start_id}")
check(sha256_file(HERE / ckpt_name) == proto["adaptation"]["start_checkpoint_sha256"], "the start checkpoint file is unchanged since the freeze")

# 3. same query windows before and after
Pt = pd.read_csv(HERE / "predictions_test_query.csv")
Pv = pd.read_csv(HERE / "predictions_val_query.csv")
q_test = set(R.window_id[(R.split == "test") & (R.role == "query")]); q_val = set(R.window_id[(R.split == "val") & (R.role == "query")])
check(set(Pt.window_id) == q_test and Pt.window_id.is_unique and Pt.y_pred_baseline.notna().all() and Pt.y_pred_adapted.notna().all(),
      "test: baseline and adapted predictions cover exactly the frozen query windows, in the same rows", f"{len(Pt)} windows")
check(set(Pv.window_id) == q_val and all(f"pred_{c['id']}" in Pv.columns for c in CANDS), "validation: every candidate predicts exactly the frozen query windows", f"{len(Pv)} windows")

# 4. no test-query tuning
T = pd.read_csv(HERE / "personalization_validation_search.csv")
pv = pd.read_csv(HERE / "personalization_validation_per_user.csv")
split_of = dict(zip(pd.read_csv(HERE / "split_manifest.csv").user, pd.read_csv(HERE / "split_manifest.csv").split))
check({split_of[u] for u in pv.user} == {"val"}, "the search table uses validation users only")
best = T.mean_user_query_macro_f1.max()
tied = T[T.mean_user_query_macro_f1 >= best - CFG6["tie_tolerance"]].copy(); tied["_lr"] = tied.lr.fillna(-1.0)
check(tied.sort_values(["epochs", "_lr"]).iloc[0].candidate == proto["selected"]["candidate"], "the frozen choice follows the written rule applied to the validation search table", proto["selected"]["candidate"])
log = (HERE / "test_access_log.txt").read_text().splitlines()
w6 = [l for l in log if "week6_test.py" in l]
t_first = datetime.datetime.fromisoformat(w6[0].split()[0]) if w6 else None
check(bool(w6) and datetime.datetime.fromisoformat(proto["frozen_at"]) <= t_first, "the protocol was frozen before the first test query was scored",
      f"frozen {proto['frozen_at']}, first test access {w6[0].split()[0] if w6 else 'none'}")
tl = pd.read_csv(HERE / "personalization_test_adaptation_log.csv")
exp = tl.n_support.map(lambda n: proto["selected"]["epochs"] * int(np.ceil(n / 64)))
check((tl.optimizer_steps == exp).all() and (tl.n_support.values == pd.read_csv(HERE / "personalization_test_results.csv").n_support.values).all(),
      "test adaptation used exactly the support windows (step counts match support sizes)")

# 5. every score traces to saved predictions
RT = pd.read_csv(HERE / "personalization_test_results.csv")
dif = 0.0
for u, g in Pt.groupby("user"):
    r = RT[RT.user == u].iloc[0]
    dif = max(dif, abs(macro_f1(g.y_true, g.y_pred_baseline) - r.baseline_macro_f1), abs(macro_f1(g.y_true, g.y_pred_adapted) - r.adapted_macro_f1))
check(dif < 1e-9, "every per-user test score is reproduced from the saved predictions", f"max difference {dif:.1e}")
SM = pd.read_csv(HERE / "personalization_test_summary.csv").iloc[0]
check(abs(SM.mean_user_change - (RT.adapted_macro_f1 - RT.baseline_macro_f1).mean()) < 1e-12 and abs(SM.mean_user_change - RT.change.mean()) < 1e-12, "the mean user change in the summary matches the per-user table")
d2 = 0.0
for c in CANDS:
    for u, g in Pv.groupby("user"):
        r = pv[(pv.candidate == c["id"]) & (pv.user == u)].iloc[0]
        d2 = max(d2, abs(macro_f1(g.y_true, g[f"pred_{c['id']}"]) - r.macro_f1))
check(d2 < 1e-9, "every validation search score is reproduced from the saved predictions", f"max difference {d2:.1e}")

# 6. independence: adapting user A first does not change user B (replayed on validation users, no test data)
_, va = load_scaled()
sets = split_by_user(va, dict(zip(R.window_id, R.role)))
ua, ub = sorted(sets)[:2]
cand = next(c for c in CANDS if c["id"] == proto["selected"]["candidate"])
cand = cand if cand["epochs"] else CANDS[-1]
sb = adapt(state0, sets[ub]["sup"]["X"], sets[ub]["sup"]["y"], ub, cand)[0]
adapt(state0, sets[ua]["sup"]["X"], sets[ua]["sup"]["y"], ua, cand)
sb2 = adapt(state0, sets[ub]["sup"]["X"], sets[ub]["sup"]["y"], ub, cand)[0]
check(state_id(sb) == state_id(sb2) and state_id(state0) == start_id, f"adapting user {ua} first does not change user {ub}'s result, and the start checkpoint is unchanged")
saved = pd.read_csv(HERE / "personalization_test_results.csv")
import torch
ck_ok = all(torch.load(HERE / "adapted_checkpoints_test" / f"user{u}.pt", weights_only=True)["end_state_id"] == e for u, e in zip(saved.user, saved.end_state_id))
check(ck_ok, "each saved adapted test checkpoint matches its recorded state ID (one separate checkpoint per user)", f"{len(saved)} checkpoints")
check(len(LABELS) == N_CLASSES == 6, "the same fixed six-class list is used for every metric")

(HERE / "week6_checks.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nALL CHECKS PASSED" if not failed else f"\n{len(failed)} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
