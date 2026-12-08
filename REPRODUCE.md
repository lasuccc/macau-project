# How to reproduce this project (HAR-PMD, watch only)

Every step is a separate Python script, run from this folder in a fresh process. Nothing depends on notebook variables. Every path is relative to the folder that holds the scripts, so the folder can live anywhere.

## 0. Environment
- Exact copy of the environment that produced the results: `conda env create -f environment_full.yml`, then `conda activate fedhar`.
- Smaller pinned version: `conda env create -f environment_pinned.yml`, then `conda activate fedhar_repro`.
- Versions, hardware and the list of required input files: environment_record.md.
- CPU only. The scripts set PyTorch to 1 thread on purpose, so runs repeat exactly on the same machine.

## 1. Data
- HAR-PMD, Zenodo doi 10.5281/zenodo.7939223, licence CC BY 4.0 (see data_licence_note.md).
- The raw data (data_publish.zip, 7.3 GB) is not in this repository. README.md has the download command and the folder it goes in.

## 2. Execution order
Run the scripts in this order. A step marked **once** writes a frozen record. Do not rerun it after test results exist.

| Step | Command | Main outputs |
|---|---|---|
| Weeks 1 and 2, raw data to windows | the commands in README.md, in the order listed there (`audit.py`, `audit_gaps.py`, `audit_windows.py`, `build_pipeline.py`, `make_splits.py`, `check_coverage.py`; helper modules `har_parser.py` and `pipeline.py`) | features_watch.csv.gz, window_manifest.csv.gz, split_manifest.csv, exclusions.csv, filter_counts.csv, alignment_audit.md |
| Week 3, baselines | `week3_prepare.py`, `train_logistic.py`, `train_mlp.py`, `diagnostics.py`, `report_validation.py` | scaler.json, evaluation_contract.json, mlp_initial_state.pt, mlp_selection.json, mlp_selected.pt |
| Week 4, FedAvg prototype | `fedavg_checks.py`, `run_fedavg.py`, `week4_addons.py` | fedavg_10round_history.csv, runtime_budget.md |
| Week 5, main comparison | `week5_candidates.py`, `week5_freeze.py` (**once**), `week5_main.py`, `week5_heterogeneity.py`, `week5_mixing.py` | candidate_E1/E3 histories and checkpoints, frozen_config.json, main_results.csv, selected_central.pt, selected_fedavg.pt, natural_vs_mixed.csv |
| Week 6, personalization | `week6_make_sets.py`, `week6_validation_search.py`, `week6_freeze.py` (**once**), `week6_test.py`, `week6_checks.py` | support_query_manifest.csv, personalization_protocol.json, personalization_test_results.csv, predictions_test_query.csv |
| Week 7, report numbers | `week7_gather_numbers.py`, `week7_report_check.py` | week7_numbers.txt, report_draft.md |
| Week 8, reproduction | `week8_environment.py`, `week8_tolerances.py` (**once**), `week8_replay.py`, `week8_retrain.py`, `week8_index.py`, `week8_finalize_report.py`, `week8_checksums.py`, `week8_checks.py`, `week8_demo.py` | reproduction/, result_to_run_index.md, artifact_checksums.csv, final_report.md, week8_checks.txt |

Shared modules: `baseline_common.py` (loading, label map, the one evaluation function), `fedavg_common.py` (clients, local training, weighted averaging), `week5_common.py` (FedAvg runner, test loader with the freeze guard), `week6_common.py`, `week8_common.py`. Settings live in preprocessing_config.json, baseline_config.json, week5_config.json, week6_config.json and week8_config.json.

## 3. Quick check without the raw data (about 2 minutes)
```
python week8_checksums.py --verify

python week8_replay.py

python week8_retrain.py --name my_check
```
The first line confirms every file matches artifact_checksums.csv. The second reloads the saved models and should print REPLAY PASS. The third retrains the Week 5 FedAvg candidates in a new clean copy (reproduction/my_check/) and should print RETRAIN EXACT on the same kind of machine. A different computer or package version may give WITHIN TOLERANCE instead. The tolerances are in reproduction/reproduction_tolerances.json.

## 4. What to expect
| Result | Value | Where |
|---|---|---|
| Selected FedAvg run | 3 local epochs, round 46 of 50, checkpoint fe7623c9b6c1 | frozen_config.json |
| FedAvg test pooled macro F1 | 0.8739 | main_results.csv |
| Central MLP test pooled macro F1 | 0.9205 | main_results.csv |
| Personalization, mean change on 12 test users | +0.0176 | personalization_test_summary.csv |

Every reported number is linked to its run in result_to_run_index.md.
