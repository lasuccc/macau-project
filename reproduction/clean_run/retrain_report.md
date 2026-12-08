# Week 8 independent training rerun

Run 2026-12-08T12:14:33 in reproduction/clean_run/ (a clean copy of the documented code and inputs). Tolerances frozen 2026-12-08T12:14:17.

**Outcome: EXACT**

| Item | Original (Week 5) | Rerun (Week 8) |
|---|---|---|
| Selected candidate | E=3 | E=3 |
| Selected round | 46 | 46 |
| Best validation macro F1 | 0.866668 | 0.866668 |
| Selected checkpoint ID | fe7623c9b6c1 | fe7623c9b6c1 |
| Test macro F1 (pooled) | 0.873895 | 0.873895 |
| Test accuracy | 0.874609 | 0.874609 |
| Training time, E=1 (not compared) | 4.5 s | 4.4 s |
| Training time, E=3 (not compared) | 7.2 s | 7.2 s |

- Checkpoint IDs identical in every round of every candidate: yes
- Client selection identical in every round: yes
- Largest per-round validation macro F1 difference: 0.0e+00
- Largest weight difference in the selected checkpoint: 0.0e+00
- Test predictions agreeing with the replay: 100.0000% of 17274 windows

Per-round comparison: retrain_comparison_history.csv. Full console output: retrain_log.txt.
