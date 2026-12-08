# Week 7 instructions (HAR-PMD): pairing decision and report draft

## What Week 7 is for
The plan has four parts: audit whether phone and watch windows can be paired, freeze matched windows if they can, run a phone versus watch comparison on those matched windows, and draft the full report.

Your Week 2 audit already answered part 1. Only 29.2% of true phone and watch pairs passed your frozen rule (80% required), because the two devices share no clock and their start offset varies from file to file. The plan covers this case in part 2: "If pairing is not reliable, submit the audit and explain why the matched comparison is omitted." It also says to keep the main watch experiment and document the limitation, and not to present unmatched Week 5 versus Week 7 scores as a controlled input comparison.

So this week you do:
1. Submit the pairing audit with a Week 7 evidence record and the reason the matched comparison is omitted.
2. Write the complete report draft.
3. Write the slide outline.

Parts 3 of the plan (retraining on a matched intersection) and fusion are skipped, and the report says so honestly.

## Files in the zip
| File | What it is |
|---|---|
| `pairing_audit_week7.md` | Ready to submit. The evidence, rule, decision and consequences, with numbers from `alignment_audit.md` |
| `report_draft_template.md` | The full report structure. Known facts are filled in, blanks (three underscores) are for your numbers |
| `slide_outline.md` | 12 slides, with the questions to be ready for |
| `progress_week7.md` | Progress note to fill in |
| `week7_gather_numbers.py` | Prints every number the report needs from your saved files (read-only) |
| `week7_report_check.py` | Checks the draft for leftover blanks, em dashes and missing sections |

## Steps (Terminal, `fedhar` environment)

### Step 0: finish Week 6
Send the Week 6 supervisor message if you have not yet. The Week 6 tag is already pushed.

### Step 1: unzip
```
cd "/Users/lucas/Macau Project"

conda activate fedhar

unzip -o ~/Downloads/week7_scripts.zip

ls pairing_audit_week7.md report_draft_template.md slide_outline.md progress_week7.md week7_gather_numbers.py week7_report_check.py
```
All six names should print.

### Step 2: read the pairing record and check it
```
open -e pairing_audit_week7.md

open -e alignment_audit.md
```
Every number in the first file should match the second. If any number differs, trust `alignment_audit.md` and tell me.

### Step 3: gather your numbers
```
python week7_gather_numbers.py > week7_numbers.txt

cat week7_numbers.txt
```
It prints your Week 5 settings and results, the natural versus mixed table, runtime, the Week 6 tables, users per split and windows per split. A file shown as MISSING means that name is not in this folder. Tell me which one.

Paste the whole output back to me. I will fill every blank in the report for you, so you do not have to guess.

### Step 4: start the report and the outline
```
cp report_draft_template.md report_draft.md

open -e report_draft.md
```
Fill every blank (three underscores) using `week7_numbers.txt`, or paste the file to me and I will give you the finished text to paste in. Sections 1 to 7, 9, 10 and 12 are already written from your own results.

Two sentences in the report need your own judgment, so read them: the "Limitations" section and the "Open question for the supervisor" line.

### Step 5: run the check
```
python week7_report_check.py
```
Every line should say PASS. A FAIL on placeholders shows the line numbers still to fill.

### Step 6: progress note
```
open -e progress_week7.md
```

### Step 7: commit, tag and push
```
git add pairing_audit_week7.md report_draft.md slide_outline.md progress_week7.md week7_numbers.txt week7_gather_numbers.py week7_report_check.py

git status
```
Check that `data/` and zip files are not listed. Then:
```
git commit -m "Week 7: pairing audit record, report draft, slide outline"

git tag week7-report-draft

git push

git push --tags
```
If GitHub gives a 500 error, your commit is safe. Retry later.

### Step 8: message your supervisor
> Hi, Week 7 is done. My Week 2 pairing audit failed the rule I froze beforehand: 29.2% of true phone and watch pairs (103 of 353) had a usable offset, against 80% required. The two devices record the same movement (82% of real pairs beat the control threshold) but share no clock, and the offset varies from file to file. So I omitted the matched phone versus watch comparison and fusion, kept the main watch experiment, and documented the reason. The full report draft and a 12-slide outline are in the repo (tag week7-report-draft). Two questions: would you like an optional phone-only versus watch-only comparison on the same users and split, clearly labeled as not matched, or should I skip it? And is learning rate 0.03 or 0.01 right for the federated model?

## What goes where
| Required submission | File |
|---|---|
| Pairing audit | `alignment_audit.md` and `pairing_audit_week7.md` |
| Matched-window manifest or reason for omission | `pairing_audit_week7.md` (sections 6 and 7) |
| Variant feature definitions | report section 4 (watch only, 30 features) |
| Frozen training settings | `frozen_config.json`, `personalization_protocol.json` |
| Saved runs and predictions | Weeks 5 and 6 outputs (see the report's section 8 and 9) |
| Comparison table | `main_results.csv`, `natural_vs_mixed.csv`, `personalization_test_summary.csv` |
| Complete report draft | `report_draft.md` |
| Slide outline | `slide_outline.md` |

## About the optional phone versus watch extra
The plan says "run a bounded phone/watch comparison where reliable pairing is possible". It is not possible here, so the plan does not require it. Your Week 2 audit also says Week 7 would compare separate phone and watch models without pairing windows. That would need a new phone feature pipeline (new parsing, new scaler, new checks), and it could never be called a controlled comparison. I recommend skipping it unless your supervisor asks for it. If they do, tell me and I will build it with the same protections as the earlier weeks.

## Common problems
- `MISSING` in `week7_numbers.txt`: a file has a different name or is in another folder. Run `ls *.csv *.json` and send me the list.
- `FAIL no ___ placeholders left`: the check prints the line numbers that still have blanks.
- Do not edit any Week 5 or Week 6 result files. Week 8 compares against them.

## Looking ahead to Week 8
Week 8 reproduces one main result. First you reload the saved scaler and checkpoint and check the saved predictions match. Then you retrain the selected natural-client FedAvg run from its saved initial state, seed and settings, and compare histories, selected round and final metrics. Two things to do now:
- Do not change or delete any Week 5 file, `mlp_initial_state.pt`, `scaler.json` or the checkpoints.
- Think about tolerances: the plan says to write them down before you compare. Your Week 4 and Week 5 runs have matched exactly so far, so this will likely be a strict comparison.
