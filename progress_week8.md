# Week 8 progress

## Environment (environment_record.md)
- Python 3.11.18, torch 2.15.0, numpy 2.4.6
- environment_full.yml and pip_freeze.txt saved, prefix line removed: yes
- No machine-specific paths in code: yes

## Reproduction
- Tolerances written before any comparison: yes (2026-12-08T12:14:17)
- Replay: PASS (max metric difference 1.1e-16; saved Week 3 and Week 6 predictions matched, 0 differences)
- Independent retrain: EXACT
- Selected again: E=3, round 46, checkpoint fe7623c9b6c1
- Optional fresh-environment rerun: skipped (the clean-copy rerun already matched exactly)

## Traceability
- result_to_run_index.md: all files present: yes
- artifact_checksums.csv written after the last edit: yes

## Report and slides
- final_report.md built, summary added: yes
- Slides: in progress

## Demo
- Ran with Wi-Fi off (demo_output.txt): yes
- Live FedAvg round matched the saved run: yes

## Data
- Licence checked on Zenodo (CC BY 4.0): yes
- Raw data not in git: yes

## Open questions
- Learning rate 0.03 or 0.01 for FedAvg (0.03 was copied from the centralized choice)
