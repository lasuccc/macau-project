# Week 6 instructions (HAR-PMD, personalization)

## What Week 6 is for
Week 5 gave you one global FedAvg model that is the same for everybody. Week 6 asks a new question:
if a new user gives you a small amount of labeled data, can you adjust the model for that one person so it works better for them?

You do it like this:
1. For every validation and test user, the first 20 percent of each recording becomes the **support** data (the labeled data the user hands over). The later 80 percent is the **query** data (the exam).
2. Each user's model starts as a fresh copy of the same global checkpoint and trains a little on that user's support windows only.
3. You score the global model and the adapted model on the same query windows and compare.

You work on HAR-PMD only. The WISDM brief is your teammate's.

## What stays fixed
- The checkpoint is the natural-client FedAvg model you froze in Week 5 (3 local epochs, round 46). The scripts read its name and hash from `frozen_config.json`.
- Same participant splits, same 30 features, same Week 3 scaler.
- Train users are not used. Only validation and test users are adapted.

## The rules the page sets, and where each is enforced
| Rule | Where |
|---|---|
| Support and query never share raw samples | `week6_make_sets.py` (time check, raw-row check, purge rules) |
| Boundaries from source timestamps, not row order or window IDs | `week6_make_sets.py` |
| Save all assignments and exclusions before evaluating | `support_query_manifest.csv`, saved with a checksum |
| Every user starts from a fresh copy of the same checkpoint | `week6_common.py` `adapt()`, logged state IDs |
| Four candidates: none, lr 0.001 x 1 epoch, lr 0.01 x 1, lr 0.01 x 3 | `week6_config.json` |
| Choose on validation users only, prefer no adaptation on a tie | `week6_freeze.py` |
| Freeze before any test query is scored | test step is blocked until `personalization_protocol.json` exists |
| Same query windows before and after | one prediction file with both columns in the same rows |
| Every score traces to saved predictions | `week6_checks.py` recomputes scores from the saved files |

## Reading (a short revisit)
McMahan et al. 2017, Section 2 and Algorithm 1. Notice that ClientUpdate is local SGD on the client's data.
Personalization here is one more local training step from the final global model, followed by no averaging.
That gives a personal model, not a new global model. It extends the workflow. It does not reproduce the paper.

## Steps (Terminal, `fedhar` environment)

### Step 0: have Week 5 committed
Check with `git status -sb`. These files from earlier weeks must be in the folder: `frozen_config.json`, the checkpoint named inside it (`candidate_E3_best.pt` if you froze 3 local epochs), `scaler.json`, `evaluation_contract.json`, `window_manifest.csv.gz`, `split_manifest.csv`, `features_watch.csv.gz`, `test_access_log.txt`.

### Step 1: unzip
```
cd "/Users/lucas/Macau Project"

conda activate fedhar

unzip -o ~/Downloads/week6_scripts.zip

ls week6_common.py week6_make_sets.py week6_validation_search.py week6_freeze.py week6_test.py week6_checks.py week6_config.json
```
All seven names should print.

### Step 2: freeze the support and query sets
```
python week6_make_sets.py
```
Every check line should say PASS. Then read the INFO lines:
- Support share should be close to 0.20.
- "Purged" tells you how many windows were removed. Windows that cross the boundary are removed. So are query windows that share a raw sample row with a support window. A few per recording is normal.
- "Users missing an activity in support" should be 0 for HAR-PMD, because every user recorded every activity.

If it stops with "lacks columns", your `window_manifest.csv.gz` is missing a column the script needs. Send me the message.

It writes `support_query_manifest.csv` (every validation and test window with its role and, if purged, the reason), `support_query_segments.csv`, `support_query_users.csv`, `support_query_checks.txt` and a checksum file. After this, do not change them. Later scripts stop if the manifest changed.

### Step 3: the validation search
```
python week6_validation_search.py
```
This adapts each of the 12 validation users four ways (none, and the three settings) and scores each on that user's query windows. No test user is loaded.
It prints a table. Look at `mean_user_query_macro_f1` and `users_improved` / `users_worse`.
It writes `personalization_validation_search.csv`, `personalization_validation_per_user.csv`, `predictions_val_query.csv`, `personalization_validation_adaptation_log.csv` and one small checkpoint per candidate and user in `adapted_checkpoints_val/`.

### Step 4: freeze the choice
```
python week6_freeze.py
```
The rule was written before you saw anything: highest mean validation-user query macro F1. A tie goes to no adaptation, then the smaller learning rate, then fewer epochs. It writes `personalization_protocol.json`.
Run it once. It refuses to run again after the protocol exists or after any test score.
If "none" wins, that is a valid result. Personalization did not help, and you report that.

### Step 5: score the test users
```
python week6_test.py
```
Each test user is adapted from the frozen checkpoint using that user's support windows, then scored on the query windows, before and after. It prints one row per user, the mean change, a bootstrap interval, and how many users improved or got worse.
It writes `personalization_test_results.csv`, `personalization_test_summary.csv`, `predictions_test_query.csv`, `personalization_per_class_recall_test.csv`, `personalization_change_plot.png`, `personalization_test_adaptation_log.csv` and one checkpoint per user in `adapted_checkpoints_test/`.

Do not compare these numbers with your Week 5 test scores. Query windows are a different, later slice of each recording.

### Step 6: the acceptance checks
```
python week6_checks.py
```
Every line should say PASS and the last should say ALL CHECKS PASSED. It writes `week6_checks.txt`. If anything says FAIL, send me the output.

### Step 7: look at the results
```
open personalization_change_plot.png

cat personalization_test_summary.csv

cat personalization_per_class_recall_test.csv
```

### Step 8: the one-page interpretation
```
cp week6_interpretation_template.md week6_interpretation.md

open -e week6_interpretation.md
```
Send me your numbers and I will help you word it.

One honesty point the page asks for: if test information influenced any decision before this experiment, label the findings exploratory. The Week 5 checkpoint was chosen on validation before any test score existed, and nothing in Week 6 depends on the Week 5 test scores. The one open item is the learning-rate question for your supervisor (0.03 or 0.01). If their answer makes you change an earlier setting after you have seen test results, say so in the interpretation and call the findings exploratory.

### Step 9: progress note
```
open -e progress_week6.md
```

### Step 10: commit and tag
```
git add *.py *.json *.csv *.md *.png *.txt *.sha256 adapted_checkpoints_val adapted_checkpoints_test

git status
```
Check that `data/` and zip files are not listed. Then:
```
git commit -m "Week 6: personalization on support and query sets"

git tag week6-personalization

git push

git push --tags
```
If the push fails, the commit is safe on your laptop. Retry later.

### Step 11: message your supervisor
> Hi, Week 6 is done. For each of the 12 validation and 12 test users I used the first 20 percent of each recording as support and the rest as query, with windows that cross the boundary purged. On validation users I compared no adaptation with three settings and froze [selected setting] before scoring any test query. On the 12 test users, mean query macro F1 went from [baseline] to [adapted] (mean change [change], [n] users improved, [n] got worse). These are query-only scores, so I did not compare them with Week 5. Each user gave about [n] labeled windows ([n] minutes). Also, is learning rate [0.03 or 0.01] the right one for the federated model?

## What goes where
| Required submission | File |
|---|---|
| Support/query manifest including purged windows | `support_query_manifest.csv` (and `support_query_segments.csv`, `support_query_users.csv`) |
| Frozen adaptation protocol | `personalization_protocol.json` |
| Validation search table | `personalization_validation_search.csv` |
| Baseline and adapted query predictions | `predictions_test_query.csv`, `predictions_val_query.csv` |
| Independent adapted checkpoints | `adapted_checkpoints_test/`, `adapted_checkpoints_val/` |
| Per-user results and change plot | `personalization_test_results.csv`, `personalization_change_plot.png` |
| One-page interpretation | `week6_interpretation.md` |
| Acceptance check | `week6_checks.txt`, `support_query_checks.txt` |

## Common problems
- `lacks columns`: your window manifest is missing a needed column. Send me the message.
- `support_query_manifest.csv changed after it was frozen`: you reran step 2 after step 3. Rerun steps 3 to 6 in order.
- `Blocked: freeze the protocol first`: run `python week6_freeze.py` after step 3.
- `Stop: the protocol is already frozen`: on purpose. Do not refreeze after seeing test scores.
- `... changed since the Week 5 freeze`: a Week 5 file was rewritten. Tell me before doing anything else.

## Looking ahead (Weeks 7 and 8)
You also sent the Week 7 and 8 plans. I have read them. I will build those when you get there. Two things matter now:

**Week 7.** The plan only allows a phone vs watch comparison if pairing is reliable, and it says not to present unmatched scores as a controlled comparison. Your Week 2 alignment audit failed (29.2% of windows paired within tolerance, against the 80% you required). So the likely Week 7 outcome is: submit that audit, explain why the matched comparison is omitted, keep the watch experiment, and write the full report draft and slide outline. An earlier idea of mine (a phone vs watch comparison without matched windows) does not fit the plan, so ask your supervisor whether they want it as a clearly labeled extra.

**Week 8.** You will independently retrain the Week 5 natural-client FedAvg model from its saved initial state and seed and compare it with the saved result. Your runs have been exactly repeatable so far (Week 4 and Week 5 reproduced to identical checkpoint IDs), so keep your Week 5 files untouched. Also keep `environment.yml` and the checkpoints safe.
