"""Step 1: freeze the support and query sets for every validation and test user. No model is touched here.
Support = the first 20 percent of each continuous segment in time. Query = the rest. Windows that cross the boundary,
or that share a raw sample row with a support window, are purged and kept in the manifest with the reason."""
import json
import sys
import numpy as np
import pandas as pd
from baseline_common import DEVICE, HERE, LABELS, out, sha256_file, sha256_ids
from week6_common import CFG6

frac, tol = CFG6["support_fraction"], CFG6["time_tolerance_s"]
S = pd.read_csv(HERE / "split_manifest.csv")
split_of = dict(zip(S.user, S.split))
M = pd.read_csv(HERE / "window_manifest.csv.gz")
need = ["window_id", "user", "activity", "device", "environment", "file", "segment", "window", "start_time", "end_time",
        "raw_row_start", "raw_row_end", "status"]
missing = [c for c in need if c not in M.columns]
assert not missing, f"window_manifest.csv.gz lacks columns {missing}. Check the Week 2 output."
M = M[(M.device == DEVICE) & (M.status == "kept")].copy()
M["split"] = M.user.map(split_of)
M = M[M.split.isin(["val", "test"])].copy()
key = [M.file, M.segment]
M["seg_t0"] = M.groupby(["file", "segment"]).start_time.transform("min")
M["seg_t1"] = M.groupby(["file", "segment"]).end_time.transform("max")
M["boundary_time"] = M.seg_t0 + frac * (M.seg_t1 - M.seg_t0)
M["role"], M["reason"] = "purged", "crosses_boundary"
sup = M.end_time <= M.boundary_time + tol
qry = (M.start_time >= M.boundary_time - tol) & ~sup
M.loc[sup, ["role", "reason"]] = ["support", ""]
M.loc[qry, ["role", "reason"]] = ["query", ""]
# a support window and a query window must not share a raw sample row (interpolation can use the sample next to the edge)
sup_row = M.raw_row_end.where(M.role == "support").groupby([M.file, M.segment]).transform("max")
share = (M.role == "query") & (M.raw_row_start <= sup_row)
M.loc[share, ["role", "reason"]] = ["purged", "shares_raw_row_with_support"]
M = M.sort_values("window_id").reset_index(drop=True)
cols = ["window_id", "user", "split", "activity", "environment", "file", "segment", "window", "start_time", "end_time",
        "raw_row_start", "raw_row_end", "seg_t0", "seg_t1", "boundary_time", "role", "reason"]
M[cols].to_csv(HERE / "support_query_manifest.csv", index=False)
(HERE / "support_query_manifest.sha256").write_text(sha256_file(HERE / "support_query_manifest.csv") + "  support_query_manifest.csv\n")

seg = M.groupby(["user", "split", "file", "segment"]).agg(
    activity=("activity", "first"), environment=("environment", "first"), n_windows=("window_id", "size"),
    segment_start=("seg_t0", "first"), segment_end=("seg_t1", "first"), boundary_time=("boundary_time", "first"),
    n_support=("role", lambda r: int((r == "support").sum())), n_query=("role", lambda r: int((r == "query").sum())),
    n_purged=("role", lambda r: int((r == "purged").sum()))).reset_index()
seg.to_csv(HERE / "support_query_segments.csv", index=False)
rows = []
for (u, sp), g in M.groupby(["user", "split"]):
    s, q = g[g.role == "support"], g[g.role == "query"]
    r = {"user": u, "split": sp, "n_support": len(s), "n_query": len(q), "n_purged": int((g.role == "purged").sum()),
         "support_share": len(s) / max(len(s) + len(q), 1)}
    for l in LABELS:
        r[f"support_{l}"] = int((s.activity == l).sum())
    for l in LABELS:
        r[f"query_{l}"] = int((q.activity == l).sum())
    r["missing_support_classes"] = ";".join(l for l in LABELS if (s.activity == l).sum() == 0)
    r["missing_query_classes"] = ";".join(l for l in LABELS if (q.activity == l).sum() == 0)
    rows.append(r)
U = pd.DataFrame(rows)
U.to_csv(HERE / "support_query_users.csv", index=False)

# ---- checks ----
checks, failed = [], []
def check(ok, text, detail=""):
    checks.append(f"{'PASS' if ok else 'FAIL'}  {text}" + (f"  ({detail})" if detail else ""))
    if not ok: failed.append(text)
contract = json.loads(out("evaluation_contract.json").read_text())
check(M.window_id.is_unique and M.role.isin(["support", "query", "purged"]).all(), "every validation and test window has exactly one role (support, query or purged)", f"{len(M)} windows")
check(set(M.user) == {u for u, s in split_of.items() if s in ("val", "test") and u in set(M.user)} and not (set(M.user) & {u for u, s in split_of.items() if s == "train"}),
      "only validation and test users appear; no training user")
check(sha256_ids(M.window_id[M.split == "val"]) == contract["val_window_hash"] and sha256_ids(M.window_id[M.split == "test"]) == contract["test_window_id_hash"],
      "the windows match the Week 3 validation and test hashes (nothing added or lost)")
g = M.groupby(["file", "segment"])
t_ok = r_ok = True
for _, d in g:
    s, q = d[d.role == "support"], d[d.role == "query"]
    if len(s) and len(q):
        t_ok &= s.end_time.max() <= q.start_time.min() + tol
        r_ok &= s.raw_row_end.max() < q.raw_row_start.min()
check(bool(t_ok), "support ends before query starts in every segment (source timestamps)")
check(bool(r_ok), "no raw sample row is shared between support and query in any segment")
mono = all((d.sort_values("start_time").raw_row_start.diff().dropna() >= 0).all() for _, d in g)
check(bool(mono), "raw row numbers increase with time inside every segment (so the row check is meaningful)")
check(bool((U.n_support > 0).all() and (U.n_query > 0).all()), "every user has at least one support window and one query window")
n_pc = int((M.reason == "crosses_boundary").sum()); n_ps = int((M.reason == "shares_raw_row_with_support").sum())
checks.append(f"INFO  purged windows: {n_pc} cross the boundary, {n_ps} share a raw row with support")
checks.append(f"INFO  support windows {int((M.role == 'support').sum())}, query windows {int((M.role == 'query').sum())}, "
              f"support share {(M.role == 'support').sum() / max((M.role != 'purged').sum(), 1):.3f}")
miss = U[U.missing_support_classes != ""]
checks.append(f"INFO  users missing an activity in support: {len(miss)}" + ("" if miss.empty else "  " + "; ".join(f"{r.user}: {r.missing_support_classes}" for r in miss.itertuples())))
(HERE / "support_query_checks.txt").write_text("\n".join(checks) + "\n")
print("\n".join(checks))
print("\nPer split:\n" + U.groupby("split")[["n_support", "n_query", "n_purged"]].agg(["sum", "min", "max"]).to_string())
sys.exit(1 if failed else 0)
