# Week 8 instructions (HAR-PMD): reproduce and present

## What Week 8 is for
Show that someone else could repeat your work, then finish the report, slides and a demo that runs without internet.

The plan has four parts:
1. **Clean environment.** Record versions, install steps, the order to run everything, and get rid of machine-specific paths.
2. **Reproduce one main result.** First a **replay**: reload the saved scaler and FedAvg checkpoint and check the predictions and metrics match. Then a **retrain**: rerun the selected natural-client FedAvg training from its saved initial state and seed, apply the original validation rule, and compare. Write the tolerances down before comparing.
3. **Final report and slides,** with every table and figure traced to a saved run.
4. **Offline demo:** load the saved model, predict held-out examples, show the main result and explain one FedAvg round.

The retrain is done in a **clean copy** (reproduction/clean_run/) that holds only the documented code and input files. It runs your own `week5_candidates.py` in fresh processes, so nothing from your original Week 5 folder can be overwritten, and nothing hidden can leak in.

## Files in the zip
| File | What it does |
|---|---|
| `week8_config.json` | Which code and input files go into the clean copy, plus the dataset details |
| `week8_common.py` | Shared helpers |
| `week8_environment.py` | Records Python, package versions and every required input file with its checksum |
| `week8_tolerances.py` | Writes the comparison tolerances. Run once, before any comparison |
| `week8_replay.py` | Replay: saved models, no training |
| `week8_retrain.py` + `week8_clean_eval.py` | Independent retrain in a clean copy, then the comparison |
| `week8_index.py` | Result-to-run index: every result linked to its script, config, checkpoint and predictions |
| `week8_finalize_report.py` | Builds final_report.md from your report_draft.md plus the Week 8 sections |
| `week8_checksums.py` | sha256 of every file in the repo |
| `week8_checks.py` | The acceptance checks |
| `week8_demo.py` | The offline demo |
| `REPRODUCE.md` | The execution order from raw data to the final numbers |
| `demo_script.md` | What to say during the demo, and answers to the presentation questions |
| `data_licence_note.md` | Dataset citation, licence (CC BY 4.0) and what the repo shares |
| `progress_week8.md` | Progress note to fill in |

## Steps (Terminal, `fedhar` environment)

### Step 1: unzip
```
cd "/Users/lucas/Macau Project"

conda activate fedhar

unzip -o ~/Downloads/week8_scripts.zip

ls week8_*.py REPRODUCE.md demo_script.md data_licence_note.md
```

### Step 2: record the environment
```
conda env export --no-builds > environment_full.yml

sed -i '' '/^prefix:/d' environment_full.yml

pip list --format=freeze > pip_freeze.txt

python week8_environment.py
```
The `sed` line removes the one line that holds your laptop's folder path. The last command prints your versions and says how many required input files are present. All should be present. If it lists MISSING files, send me the list.

Check for machine-specific paths in the code. This should print nothing:
```
grep -n "/Users/" *.py *.json
```

### Step 3: write the tolerances (once)
```
python week8_tolerances.py
```
This fixes what counts as a match before anything is compared. Exact is expected, because your Weeks 4 and 5 runs already repeated exactly. Do not run it again later.

### Step 4: replay
```
python week8_replay.py
```
Every line should say PASS and the end should say REPLAY PASS. What you should see with your numbers:
- FedAvg test predictions identical to the saved Week 6 baseline predictions: 13706 windows, 0 differ.
- FedAvg validation predictions identical to the saved Week 6 "none" predictions: 13703 windows, 0 differ.
- Every metric in main_results.csv matched, with a max difference around 1e-16.

There is also one INFO line about `pred_mlp_lr0.03.csv`. It is information only. Tell me the percentage it prints.

### Step 5: independent retrain
```
python week8_retrain.py
```
It takes about a minute. It copies the documented files into reproduction/clean_run/, retrains both Week 5 candidates there, picks again with the original rule, scores test once and compares. What you should see:
- Selected candidate E=3, round 46, checkpoint fe7623c9b6c1, the same as Week 5.
- Test macro F1 (pooled) 0.873895 in both columns.
- RETRAIN EXACT.

If it says WITHIN TOLERANCE or NOT REPRODUCED, send me the whole output. The plan asks you to investigate differences, and I will help.

### Step 6 (optional): rerun from a fresh environment
This is stronger evidence, but it needs internet for the install and about 10 minutes. Skip it if you are short of time.
```
conda env create -f environment_pinned.yml

conda activate fedhar_repro

python week8_retrain.py --name fresh_env

conda activate fedhar
```
A new environment can give WITHIN TOLERANCE instead of EXACT, because a different package build can change the last digits. Either result is fine to report.

### Step 7: the result-to-run index
```
python week8_index.py
```
It should end with "Every file named in the index exists." If it lists MISSING files, send me the list. A file may just have a slightly different name on your laptop.

### Step 8: the final report
If your supervisor sent comments on the Week 7 draft, paste them to me first and I will give you the changes for `report_draft.md`. Then:
```
python week8_finalize_report.py

open -e final_report.md
```
It adds four sections: 13 Reproduction (filled from your replay and retrain), 14 Traceability, 15 Environment and 16 Data and licence. Read section 13 and check it matches what steps 4 and 5 printed.
If you need to rebuild it after editing `report_draft.md`, use `python week8_finalize_report.py --force`. This overwrites any edits made directly in `final_report.md`.

### Step 9: rehearse the demo offline
Turn Wi-Fi off. Then:
```
python week8_demo.py | tee demo_output.txt
```
Check that part 5 says "Same as the saved run: YES" and the last line says "End of demo." Then rehearse it the way you will present it:
```
python week8_demo.py --pause
```
Press Enter to move through the parts. `demo_script.md` says what to say at each part and has answers to the five presentation questions. `--user 74` shows the test user the global model found hardest.
Turn Wi-Fi back on.

### Step 10: progress note
```
open -e progress_week8.md
```

### Step 11: checksums (after every other edit)
```
python week8_checksums.py
```
Both lines should say PASS. Run this last, because any edit after it (even rerunning the demo) changes a file. If you change anything later, run it again.

### Step 12: acceptance checks
```
python week8_checks.py
```
It should end with ALL CHECKS PASSED. If anything says FAIL, send me the output.

### Step 13: commit, tag and push
```
git add week8_*.py week8_config.json REPRODUCE.md WEEK8_INSTRUCTIONS.md data_licence_note.md demo_script.md progress_week8.md final_report.md result_to_run_index.csv result_to_run_index.md artifact_checksums.csv environment_record.json environment_record.md environment_pinned.yml environment_full.yml pip_freeze.txt demo_output.txt week8_checks.txt reproduction

git add -f test_access_log.txt

git status
```
Check that `data/`, zip files and any `.csv.gz` inside `reproduction/` are not listed (a small `.gitignore` inside the clean copy keeps those out). Then:
```
git commit -m "Week 8: environment, replay, independent retrain, index, checksums, final report, offline demo"

git tag week8-final

git push

git push --tags
```
If GitHub gives a 500 error, the commit is safe. Retry later.

### Step 14: message your supervisor
> Hi, Week 8 is done. I wrote the tolerances first, then replayed the saved scaler and checkpoints: every Week 5 metric and all saved predictions matched exactly. I then retrained the selected natural-client FedAvg run from its saved initial state and seed in a clean copy of the code and inputs. The original validation rule picked the same candidate and round again (3 local epochs, round 46), with the same checkpoint ID and test macro F1 0.8739 [change this if your result differs]. The central MLP was replayed only. Final report, result-to-run index, checksums, reproduction instructions and an offline demo are in the repo (tag week8-final). The raw data is not included; the dataset is CC BY 4.0 and cited in the report.

### Step 15: slides
Tell me when steps 4 and 5 are done and I will build the final slide deck from `slide_outline.md` and your real numbers.

## What goes where
| Required submission | File |
|---|---|
| Final report | `final_report.md` |
| Presentation slides | the deck (step 15) |
| Runnable scripts | all `*.py`, in the order in `REPRODUCE.md` |
| Environment specification | `environment_full.yml`, `environment_pinned.yml`, `environment_record.md`, `pip_freeze.txt` |
| Reproduction instructions and logs | `REPRODUCE.md`, `reproduction/replay/replay_report.md`, `reproduction/clean_run/retrain_log.txt`, `reproduction/clean_run/retrain_report.md` |
| Saved checkpoints and predictions | `selected_*.pt`, `candidate_*.pt`, `adapted_checkpoints_*/`, `reproduction/replay/replay_predictions_*.csv`, `predictions_*_query.csv` |
| Split and window manifests | `split_manifest.csv`, `window_manifest.csv.gz`, `support_query_manifest.csv` |
| Result-to-run index | `result_to_run_index.md` |
| Artifact checksums | `artifact_checksums.csv` |
| Offline demonstration | `week8_demo.py`, `demo_script.md`, `demo_output.txt` |
| Dataset redistribution check | `data_licence_note.md` |

## Common problems
- `Blocked: write the tolerances first`: run step 3.
- `Stop: tolerances were already written`: on purpose. They must stay as they were before the comparisons.
- `Run python week8_replay.py first`: the retrain compares with the replay, so run step 4 before step 5.
- `Stop: reproduction/clean_run already exists`: the retrain already ran. To run it again, keep the old one with `mv reproduction/clean_run reproduction/clean_run_old`.
- `The clean-copy run of week5_candidates.py failed. A file the code needs is not in the clean copy`: send me the output. The fix is one name added to `week8_config.json`.
- Replay says a frozen file changed: send me the file name before doing anything else.
- `FAIL every file matches artifact_checksums.csv`: something changed after step 11. Run `python week8_checksums.py` again, then step 12.
