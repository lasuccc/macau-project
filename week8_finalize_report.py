"""Step 6: final_report.md = your Week 7 report_draft.md plus the Week 8 sections (reproduction, traceability, environment, data licence).
Numbers are read from the saved Week 8 outputs. It will not overwrite final_report.md unless you add --force."""
import json
import sys
from baseline_common import HERE
from week8_common import CFG8, REPRO

dst = HERE / "final_report.md"
if dst.exists() and "--force" not in sys.argv:
    sys.exit("Stop: final_report.md already exists (it may have your own edits). Use --force to rebuild it from report_draft.md.")
t = (HERE / "report_draft.md").read_text()
rp = json.loads((REPRO / "replay" / "replay_summary.json").read_text())
rt = json.loads((REPRO / "clean_run" / "retrain_summary.json").read_text())
env = json.loads((HERE / "environment_record.json").read_text())
tol = json.loads((REPRO / "reproduction_tolerances.json").read_text())
swaps = [("Draft for Week 7. Every number comes from a saved file in the project folder (week7_numbers.txt lists them).",
          "Final report (Week 8). Every number comes from a saved file; result_to_run_index.md links each result to its run."),
         ("Week 8 will add the independent retraining check of the selected FedAvg run.",
          "Week 8 added a replay of the saved models and an independent retrain of the selected FedAvg run (section 13)."),
         ("Completed: Weeks 1 to 6 as above, plus the pairing audit and its decision.",
          "Completed: Weeks 1 to 6 as above, the pairing audit and its decision, and the Week 8 reproduction.")]
for old, new in swaps:
    if old in t:
        t = t.replace(old, new)
    else:
        print(f"NOTE: line not found, left as it is: {old[:60]}...")
o, n = rt["original_selection"], rt["rerun_selection"]
same = "the same" if (o["local_epochs"], o["round"]) == (n["local_epochs"], n["round"]) else "a different"
div = "" if rt["all_checkpoint_ids_identical"] else (" Checkpoint IDs first differ at " +
                                                     ", ".join(f"E={k}: round {v}" for k, v in rt["first_divergent_round"].items() if v) + ".")
t += f"""
## 13. Reproduction (Week 8)
Tolerances were written to reproduction/reproduction_tolerances.json at {tol['frozen_at']}, before any comparison.

**Replay (no training).** The saved scaler and the saved central and FedAvg checkpoints were reloaded and used to predict the frozen validation and test windows ({rp['test_windows']:,} test windows). Outcome: {rp['outcome']}. Every metric in main_results.csv was reproduced (largest difference {rp['max_metric_abs_diff']:.1e}), and the FedAvg predictions matched the saved Week 6 predictions window by window. Replayed predictions are saved in reproduction/replay/.

**Independent retrain.** The natural-client FedAvg configuration was rerun from the saved initial state (mlp_initial_state.pt), seed {json.loads((HERE / 'week5_config.json').read_text())['seed']}, the saved participant splits and the Week 5 settings, in a clean copy of the documented code and inputs (reproduction/clean_run/), in fresh processes. Both candidates (1 and 3 local epochs) were retrained, and the original validation rule was applied again before the test windows were scored once. Outcome: **{rt['outcome']}**.
- Selected: E={n['local_epochs']}, round {n['round']} ({same} choice as Week 5: E={o['local_epochs']}, round {o['round']}).
- Checkpoint ID {n['checkpoint_id']} (Week 5: {o['checkpoint_id']}). Checkpoint IDs identical in every round: {'yes' if rt['all_checkpoint_ids_identical'] else 'no'}.{div}
- Best validation macro F1 {n['val_macro_f1']:.4f} (Week 5: {o['val_macro_f1']:.4f}). Test pooled macro F1 {rt['test_macro_f1_pooled_rerun']:.4f} (Week 5: {rt['test_macro_f1_pooled_original']:.4f}).
- Test predictions agree with the replay on {rt['test_prediction_agreement_with_replay']:.2%} of windows.
- Runtime is reported, not compared: about {sum(v['rerun_s'] for v in rt['runtime'].values()):.0f} s for both candidates.

**What was retrained and what was only replayed.** Independently retrained: the Week 5 natural-client FedAvg candidates and the selected FedAvg model. Replayed only: the central MLP. Not reproduced in Week 8: the mixing control, the personalization runs (their scores are recomputed from saved predictions by week6_checks.py) and the feature pipeline from raw data (7.3 GB). One seed and one machine, so this shows the run is repeatable, not that the result holds across seeds.

## 14. Traceability
- result_to_run_index.md: each result, its numbers file, script, configuration, checkpoint, prediction file and run type.
- artifact_checksums.csv: sha256 of every file in the repository.
- REPRODUCE.md: the execution order from raw data to the final numbers.
- test_access_log.txt: every time the test windows were opened, with the script name.

## 15. Environment
Python {env['python']}, {', '.join(f'{k} {v}' for k, v in env['packages'].items() if v)}. {env['platform']}, CPU only, one PyTorch thread. Files: environment_record.md, environment_pinned.yml, environment_full.yml.

## 16. Data and licence
{CFG8['dataset']['name']}: Woo Y, Hwang S, Oh S, Kang M, Lee S, Kim J, Cha J, Kim KK. Human Activity Recognition Dataset for Pedestrians with Mobility Disabilities. Scientific Data 13, 211 (2026), doi {CFG8['dataset']['paper_doi']}. Data on Zenodo, doi {CFG8['dataset']['dataset_doi']}, licence {CFG8['dataset']['licence']}. The raw data is not redistributed in this repository. Derived window features and manifests are included with this attribution (see data_licence_note.md).
"""
dst.write_text(t)
left = [i + 1 for i, l in enumerate(t.splitlines()) if "___" in l]
print(f"Wrote final_report.md ({len(t.split())} words). Replay {rp['outcome']}, retrain {rt['outcome']}.")
if left:
    print(f"Blanks left on lines {left}. Fill them before submitting.")
print("Next: python week8_checksums.py")
