"""Step 5: the result-to-run index. Every result in the report is linked to the saved run (script), configuration,
checkpoint and prediction file it comes from, with a checksum of the table that holds the numbers.
Writes result_to_run_index.csv and result_to_run_index.md. Read-only for everything else."""
import glob
import json
import pandas as pd
from baseline_common import HERE
from week8_common import REPRO, short

frozen = json.loads((HERE / "frozen_config.json").read_text())
FC, FF = frozen["central"], frozen["federated"]
E = FF["candidate_local_epochs"]
rs = {}
p = REPRO / "clean_run" / "retrain_summary.json"
if p.exists():
    rs = json.loads(p.read_text())
mixed_ck = ";".join(sorted(glob.glob("*mixed*.pt", root_dir=HERE))) or "none saved"
R = [
    ("R1", "2, 3, 5", "Participants, windows per split, exclusions", "split_manifest.csv;window_manifest.csv.gz;filter_counts.csv;exclusions.csv",
     "build_pipeline.py;make_splits.py", "preprocessing_config.json", "", "", "data pipeline, run once (Week 2)"),
    ("R2", "4", "Features and training-only scaler", "features_watch.csv.gz;scaler.json;feature_columns.txt",
     "build_pipeline.py;week3_prepare.py", "preprocessing_config.json", "", "", "run once (Weeks 2 and 3); scaler reloaded in the Week 8 replay"),
    ("R3", "6", "Central MLP learning-rate selection on validation", "mlp_selection.json;mlp_history_lr0.01.csv;mlp_history_lr0.03.csv",
     "train_mlp.py", "baseline_config.json", FC["checkpoint"], f"pred_mlp_lr{FC['lr']}.csv", "trained once (Week 3); replayed in Week 8"),
    ("R4", "6", "FedAvg candidates (1 and 3 local epochs) on validation", "candidates_validation_summary.csv;candidate_E1_history.csv;candidate_E3_history.csv;fedavg_candidates_validation.png",
     "week5_candidates.py", "week5_config.json;frozen_config.json", "candidate_E1_best.pt;candidate_E3_best.pt", "reproduction/replay/replay_predictions_validation.csv",
     "INDEPENDENTLY RETRAINED in Week 8 (reproduction/clean_run)"),
    ("R5", "8", "Main comparison: central versus FedAvg on test users", "main_results.csv;per_user_metrics.csv;test_per_user_comparison.csv;confusion_test_central_vs_fedavg.png",
     "week5_main.py", "frozen_config.json", "selected_central.pt;selected_fedavg.pt", "reproduction/replay/replay_predictions_test.csv",
     "FedAvg row independently retrained and replayed; central row replayed only"),
    ("R6", "8", "Natural versus mixed clients", "natural_vs_mixed.csv;mixed_history.csv;reassignment_manifest.csv",
     "week5_mixing.py", "week5_config.json", mixed_ck, "none saved (metrics only)", "trained once (Week 5); not reproduced"),
    ("R7", "8", "Client heterogeneity measures", "mixing_heterogeneity_summary.csv", "week5_heterogeneity.py", "week5_config.json", "", "",
     "computed once (Week 5); deterministic, no training"),
    ("R8", "6", "Compute budget (steps, examples, runtime)", "main_results.csv;frozen_config.json;runtime_budget.md", "week5_main.py;run_fedavg.py",
     "frozen_config.json", "", "", "recorded during the runs; runtime rechecked in the Week 8 retrain"),
    ("R9", "9", "Personalization: validation search and frozen choice", "personalization_validation_search.csv;personalization_validation_per_user.csv",
     "week6_validation_search.py;week6_freeze.py", "week6_config.json;personalization_protocol.json", "adapted_checkpoints_val/", "predictions_val_query.csv",
     "trained once (Week 6); scores recomputed from predictions by week6_checks.py"),
    ("R10", "9", "Personalization: test users before and after", "personalization_test_results.csv;personalization_test_summary.csv;personalization_per_class_recall_test.csv;personalization_change_plot.png",
     "week6_test.py", "personalization_protocol.json", "adapted_checkpoints_test/", "predictions_test_query.csv",
     "trained once (Week 6); baseline column matches the Week 8 replay exactly"),
    ("R11", "9", "Support and query sets", "support_query_manifest.csv;support_query_checks.txt;support_query_users.csv", "week6_make_sets.py",
     "week6_config.json", "", "", "built once (Week 6), checksum in support_query_manifest.sha256"),
    ("R12", "10", "Phone and watch pairing audit (matched comparison omitted)", "alignment_audit.md;pairing_audit_week7.md", "see progress_week2.md",
     "preprocessing_config.json", "", "", "computed once (Week 2); not a model result"),
    ("R13", "13", "Week 8 replay of the saved checkpoints", "reproduction/replay/replay_metrics.csv;reproduction/replay/replay_summary.json",
     "week8_replay.py", "reproduction/reproduction_tolerances.json", "selected_central.pt;selected_fedavg.pt",
     "reproduction/replay/replay_predictions_test.csv;reproduction/replay/replay_predictions_validation.csv", "replay"),
    ("R14", "13", "Week 8 independent retrain of the selected FedAvg run", "reproduction/clean_run/retrain_summary.json;reproduction/clean_run/retrain_comparison_history.csv",
     "week8_retrain.py;week8_clean_eval.py;week5_candidates.py", "reproduction/reproduction_tolerances.json;week8_config.json",
     f"reproduction/clean_run/candidate_E{E}_best.pt", "reproduction/clean_run/retrain_test_predictions.csv",
     f"independent retrain; outcome {rs.get('outcome', 'not run yet')}"),
]
rows, missing = [], []
for rid, sec, what, tables, script, config, ckpt, pred, kind in R:
    def present(field):
        out_ = []
        for f in [x for x in field.split(";") if x and not x.startswith("see ") and not x.startswith("none")]:
            ok = (HERE / f).exists()
            if not ok:
                missing.append(f"{rid}: {f}")
            out_.append(ok)
        return all(out_)
    ok = all(present(x) for x in (tables, script, config, ckpt, pred))
    first = tables.split(";")[0]
    rows.append({"result": rid, "report_section": sec, "what": what, "numbers_in": tables, "script": script, "config": config,
                 "checkpoint": ckpt, "predictions": pred, "run_type": kind, "all_files_present": ok,
                 "numbers_file_sha256_16": short(HERE / first) if (HERE / first).exists() else "MISSING"})
D = pd.DataFrame(rows)
D.to_csv(HERE / "result_to_run_index.csv", index=False)
md = ["# Result-to-run index", "", "Each result in final_report.md, where its numbers are saved, and the run that produced them.",
      "Checksums of every file are in artifact_checksums.csv. Run type says which results were independently retrained and which were only replayed.", "",
      "| Result | Section | What | Numbers in | Script | Config | Checkpoint | Predictions | Run type |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append("| " + " | ".join(str(r[k]).replace(";", ", ") or "-" for k in
              ["result", "report_section", "what", "numbers_in", "script", "config", "checkpoint", "predictions", "run_type"]) + " |")
(HERE / "result_to_run_index.md").write_text("\n".join(md) + "\n")
print(D[["result", "report_section", "what", "all_files_present"]].to_string(index=False))
if missing:
    print("\nMISSING files (send this list to Claude; a name may simply be different on your laptop):")
    print("\n".join("  " + m for m in missing))
else:
    print("\nEvery file named in the index exists.")
print("Wrote result_to_run_index.csv and result_to_run_index.md. Next: python week8_finalize_report.py")
