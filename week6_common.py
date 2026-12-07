"""Shared Week 6 pieces: config, the frozen starting checkpoint, per-user support/query sets, independent adaptation."""
import copy
import json
import numpy as np
import pandas as pd
import torch
from baseline_common import HERE, LABELS, N_CLASSES, macro_f1, sha256_file
from fedavg_common import make_model, state_id
from week5_common import load_state, load_test, local_train5   # load_test is re-exported for week6_test.py

CFG6 = json.loads((HERE / "week6_config.json").read_text())
MANIFEST = HERE / "support_query_manifest.csv"
CANDS = CFG6["candidates"]


def load_start_checkpoint():
    """The natural-client FedAvg checkpoint frozen in Week 5. The file hash must still match."""
    frozen = json.loads((HERE / "frozen_config.json").read_text())
    name = frozen["federated"]["checkpoint"]
    assert sha256_file(HERE / name) == frozen["file_sha256"][name], f"{name} changed since the Week 5 freeze"
    state = load_state(HERE / name)
    return state, name, state_id(state)


def verify_manifest():
    want = (HERE / "support_query_manifest.sha256").read_text().split()[0]
    assert sha256_file(MANIFEST) == want, "support_query_manifest.csv changed after it was frozen. Rerun week6_make_sets.py and everything after it."
    return pd.read_csv(MANIFEST)


def predict(state, X):
    model = make_model()
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(np.ascontiguousarray(X))).argmax(1).numpy()


def adapt(start_state, X, y, user, cand):
    """Independent adaptation: a fresh copy of the start state, support data of ONE user, nothing carried over."""
    if cand["epochs"] == 0:
        return {k: v.clone() for k, v in start_state.items()}, 0.0, 0
    client = {"X": torch.from_numpy(np.ascontiguousarray(X)), "y": torch.from_numpy(np.ascontiguousarray(y)).long(), "n": int(len(y))}
    return local_train5(start_state, client, cand["lr"], 0, int(user), cand["epochs"], CFG6["seed"])


def split_by_user(pack, role_map):
    """For each user: support arrays and query arrays, from the frozen manifest. Purged windows are in neither."""
    out_ = {}
    roles = np.array([role_map[i] for i in pack["ids"]])          # KeyError means a window is missing from the manifest
    for u in sorted(set(pack["users"])):
        m = pack["users"] == u
        s, q = m & (roles == "support"), m & (roles == "query")
        out_[int(u)] = {"sup": {k: pack[k][s] for k in ("X", "y", "ids")}, "qry": {k: pack[k][q] for k in ("X", "y", "ids")},
                        "n_purged": int((m & (roles == "purged")).sum())}
        assert set(out_[int(u)]["sup"]["ids"]).isdisjoint(set(out_[int(u)]["qry"]["ids"]))
    return out_


def f1_acc(y, pred):
    return float(macro_f1(y, pred)), float((np.asarray(y) == np.asarray(pred)).mean())
