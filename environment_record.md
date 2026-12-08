# Environment record

Recorded 2026-12-08T12:14:01 by week8_environment.py.

| Item | Value |
|---|---|
| Python | 3.11.18 |
| Conda environment | fedhar |
| Platform | macOS-26.5.1-arm64-arm-64bit |
| CPU cores | 8 (scripts use 1 PyTorch thread on purpose) |
| Device | CPU |
| numpy | 2.4.6 |
| pandas | 3.0.6 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| torch | 2.15.0 |
| matplotlib | 3.11.2 |

## Install

Exact copy of the original environment: `conda env create -f environment_full.yml`.
Minimal pinned version: `conda env create -f environment_pinned.yml`, then `conda activate fedhar_repro`.

## Dataset

- HAR-PMD, Zenodo doi 10.5281/zenodo.7939223, paper doi 10.1038/s41597-025-06527-y
- Licence: CC BY 4.0
- Raw data: not in the repo (7.3 GB); see README.md for the download

## Required input files

| File | Present | sha256 (first 16) |
|---|---|---|
| baseline_common.py | yes | 5e95bf885791786d |
| fedavg_common.py | yes | 5beec0ed35a9e470 |
| week5_common.py | yes | 34a45191981cdc5b |
| week5_candidates.py | yes | d4d62906fca6bb31 |
| preprocessing_config.json | yes | 20c58a11ff58fba9 |
| baseline_config.json | yes | d69f7845707346d6 |
| week5_config.json | yes | 7fdf8adece575c62 |
| feature_columns.txt | yes | 424721f66c2cf790 |
| features_watch.csv.gz | yes | 1fbb3430b53c0390 |
| window_manifest.csv.gz | yes | d44f3a4d3f00411e |
| split_manifest.csv | yes | 2ad320eed81d12c2 |
| scaler.json | yes | f1da349dc2e271bb |
| evaluation_contract.json | yes | 5bb4fc283ef68bf5 |
| mlp_initial_state.pt | yes | 82914526a64f40a4 |
| mlp_selection.json | yes | 6a388a80aaadb18d |
| candidate_E1_history.csv | yes | edcec2a7aa83b7f0 |
| candidate_E3_best.pt | yes | c5c77edc1d2dc640 |
| candidate_E3_history.csv | yes | 7d572ba76046917a |
| candidates_validation_summary.csv | yes | 0cca97884b330692 |
| mlp_selected.pt | yes | bdf7d3b4404a7c9e |
| frozen_config.json | yes | d9020f6786c8b444 |
| selected_central.pt | yes | bdf7d3b4404a7c9e |
| selected_fedavg.pt | yes | c5c77edc1d2dc640 |
