"""Step 2: write down the comparison tolerances BEFORE any replay or retrain is compared. Run once."""
import json
import sys
from week8_common import REPRO, TOL_FILE, now, write_json

if TOL_FILE.exists():
    sys.exit(f"Stop: tolerances were already written at {json.loads(TOL_FILE.read_text())['frozen_at']}. Do not change them after a comparison.")
if (REPRO / "replay").exists() or any(REPRO.glob("*/retrain_summary.json")):
    sys.exit("Stop: a comparison already ran, so tolerances written now would not be 'before'. Tell Claude.")
tol = {
    "frozen_at": now(),
    "note": "Written before any Week 8 replay or retrain was compared. Expected: exact, because Weeks 4 and 5 already reproduced exactly on this machine (fixed seeds, 1 CPU thread).",
    "replay": {
        "predictions": "identical class for every window (0 differences) where saved predictions exist",
        "metric_abs_tol": 1e-9,
        "per_user_macro_f1_abs_tol": 1e-9},
    "retrain": {
        "exact": {
            "checkpoint_ids": "identical for every round of every candidate",
            "selected_candidate": "identical",
            "selected_round": "identical",
            "selected_weights_max_abs_diff": 0.0},
        "within_tolerance": {
            "client_selection": "identical in every round",
            "selected_candidate": "identical",
            "selected_round": "identical, or the rerun's best validation macro F1 within 0.002 of the original",
            "round_val_macro_f1_max_abs_diff": 0.005,
            "test_macro_f1_pooled_abs_diff": 0.005,
            "test_prediction_agreement_min": 0.99},
        "not_compared": ["round_time_s", "runtime_cum_s (reported only, timing changes from run to run)"]},
    "outcomes": "EXACT if every exact condition holds. WITHIN TOLERANCE if not exact but every within_tolerance condition holds. NOT REPRODUCED otherwise; the first round where checkpoint IDs differ is reported and investigated."}
write_json(TOL_FILE, tol)
print(f"Tolerances written to reproduction/reproduction_tolerances.json at {tol['frozen_at']}.")
print("Next: python week8_replay.py")
