"""Offline demonstration. Needs no download or network: everything comes from files in this folder.
python week8_demo.py            runs straight through
python week8_demo.py --pause    waits for Enter between sections (use this when presenting)
python week8_demo.py --user 74  shows examples from that test user"""
import json
import sys
import numpy as np
import pandas as pd
import torch
from baseline_common import DEVICE, FEATURES, HERE, LABELS, read_features, sha256_file
from fedavg_common import aggregate, build_clients, evaluate_global, initial_state, make_model, select_clients, state_id
from week5_common import CFG, fed_lr, load_state, load_test, local_train5

PAUSE = "--pause" in sys.argv
pd.set_option("display.width", 160)


def section(title):
    if PAUSE:
        input("\n[Enter for the next part] ")
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


frozen = json.loads((HERE / "frozen_config.json").read_text())
FC, FF = frozen["central"], frozen["federated"]
E = int(FF["candidate_local_epochs"])

section("1. The data and why the split is by user")
S = pd.read_csv(HERE / "split_manifest.csv")
print(S.groupby("split").user.nunique().rename("users").to_string())
sets = {s: set(S.user[S.split == s]) for s in ("train", "val", "test")}
print("Users in more than one split:", len((sets["train"] & sets["val"]) | (sets["train"] & sets["test"]) | (sets["val"] & sets["test"])))
print("One person's windows look alike. If the same person sat in training and test, the test score would be too high.")
print("So every person is in exactly one split, and FedAvg clients are training users only.")

section("2. Load the saved preprocessing and the two saved models")
sc = json.loads((HERE / "scaler.json").read_text())
print(f"scaler.json: {len(sc['features'])} features, fitted on training users only")
models = {}
for label, fname, ref in (("Central MLP", "selected_central.pt", FC["checkpoint"]), (f"FedAvg MLP (E={E})", "selected_fedavg.pt", FF["checkpoint"])):
    st = load_state(HERE / fname)
    ok = sha256_file(HERE / fname) == frozen["file_sha256"].get(ref, sha256_file(HERE / ref))
    models[label] = st
    print(f"{label:18s} {fname:20s} checkpoint {state_id(st)}  file matches the frozen record: {'yes' if ok else 'NO'}")

section("3. Predict held-out examples (test users, never used for training or choosing settings)")
te = load_test("week8_demo.py")
users = sorted(set(te["users"]))
u = int(sys.argv[sys.argv.index("--user") + 1]) if "--user" in sys.argv else users[0]
F = read_features(DEVICE).set_index("window_id")
rows = []
for k, act in enumerate(LABELS):
    idx = np.where((te["users"] == u) & (te["y"] == k))[0]
    if len(idx) == 0:
        continue
    i = idx[len(idx) // 2]
    raw = F.loc[te["ids"][i], FEATURES].to_numpy(dtype=float)
    x = ((raw - np.array(sc["mean"])) / np.array(sc["scale"])).astype(np.float32)
    assert np.array_equal(x, te["X"][i]), "manual scaling differs from the pipeline"
    if k == 0:
        print(f"Example: window {te['ids'][i]}")
        print("  first 3 raw features:   ", np.round(raw[:3], 4), FEATURES[:3])
        print("  after the saved scaler: ", np.round(x[:3], 4))
    p = {}
    for label, st in models.items():
        m = make_model(); m.load_state_dict(st); m.eval()
        with torch.no_grad():
            pr = torch.softmax(m(torch.from_numpy(x[None])), 1)[0].numpy()
        p[label] = f"{LABELS[int(pr.argmax())]} ({pr.max():.2f})"
    rows.append({"true activity": act, **p})
print(f"\nTest user {u}, one window per activity (predicted class and its probability):")
print(pd.DataFrame(rows).to_string(index=False))

section("4. The main results (all from saved files)")
M = pd.read_csv(HERE / "main_results.csv")
print(M[M.split == "test"][["model", "n_eval_windows", "n_eval_users", "accuracy", "macro_f1_pooled", "macro_f1_user_mean"]].round(4).to_string(index=False))
try:
    N = pd.read_csv(HERE / "natural_vs_mixed.csv")
    print("\nNatural clients (one person each) versus mixed clients (same windows shuffled across clients):")
    print(N[["condition", "val_macro_f1_best", "test_macro_f1_pooled"]].round(4).to_string(index=False))
except Exception as e:
    print("\n(natural_vs_mixed.csv could not be shown:", type(e).__name__, ")")
if (HERE / "personalization_test_summary.csv").exists():
    P = pd.read_csv(HERE / "personalization_test_summary.csv").iloc[0]
    print(f"\nPersonalization, {int(P.n_users)} test users, query windows only: {P.mean_baseline_macro_f1:.4f} -> {P.mean_adapted_macro_f1:.4f} "
          f"({int(P.users_improved)} improved, {int(P.users_worse)} worse)")
rs = HERE / "reproduction" / "clean_run" / "retrain_summary.json"
if rs.exists():
    print("Week 8 independent retrain of the FedAvg run:", json.loads(rs.read_text())["outcome"])
print("Phone versus watch: not compared; pairing audit failed (29.2% of pairs, 80% needed). See pairing_audit_week7.md.")

section(f"5. One FedAvg round, recomputed live (round 1 of the selected E={E} run)")
clients, va = build_clients()
state0 = initial_state()
rng = np.random.default_rng(CFG["seed"])
sel = select_clients(rng, sorted(clients), CFG["clients_per_round"])
lr = fed_lr()
total = sum(clients[c]["n"] for c in sel)
print(f"Start: the shared initial model (checkpoint {state_id(state0)}). The server picks {len(sel)} of {len(clients)} clients at random (seed {CFG['seed']}).")
states, counts = [], []
for c in sel:
    s, loss, steps = local_train5(state0, clients[c], lr, 1, c, E, CFG["seed"])
    states.append(s); counts.append(clients[c]["n"])
    print(f"  client {c:4d}: {clients[c]['n']:5d} windows, {E} local epoch(s), {steps:3d} SGD steps, local loss {loss:.3f}, weight {clients[c]['n'] / total:.3f}")
new = aggregate(states, counts)
res, _, _ = evaluate_global(new, va)
H = pd.read_csv(HERE / f"candidate_E{E}_history.csv")
h1 = H[H["round"] == 1].iloc[0]
print(f"Server: new model = weighted average of the {len(sel)} client models (weight = client windows / {total}).")
print(f"New global checkpoint {state_id(new)}, validation macro F1 {res['macro_f1_pooled']:.4f}")
print(f"Saved Week 5 history, round 1: checkpoint {h1.checkpoint_id}, validation macro F1 {h1.val_macro_f1:.4f}")
print("Same as the saved run:", "YES" if state_id(new) == h1.checkpoint_id else "NO")
print("Only model weights travel between clients and server. The raw windows never leave the client.")

section("6. Validation versus testing")
print(f"Week 5 settings frozen: {frozen.get('frozen_at', '?')}")
pp = HERE / "personalization_protocol.json"
if pp.exists():
    print(f"Week 6 protocol frozen: {json.loads(pp.read_text())['frozen_at']}")
print("Every time the test users were opened (test_access_log.txt):")
for line in (HERE / "test_access_log.txt").read_text().strip().splitlines():
    print("  " + line)
print("Validation users chose every setting. Test users were scored only after each freeze.")

section("7. What this simulation is not")
for s in ["All clients ran on one laptop, one after another, so there was no network, no delay and no client dropping out.",
          "Clients were whole people with clean labels. Real devices would have unlabeled, messy data and uneven battery and connection.",
          "No privacy protection beyond keeping data local: no secure aggregation, no differential privacy.",
          "One seed, 36 training clients, 12 test users. The numbers describe this run; they are not a tested claim about every setting."]:
    print("- " + s)
print("\nEnd of demo.")
