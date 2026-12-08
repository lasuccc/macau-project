# Personalized Federated Learning for Wearable Activity Recognition (HAR-PMD)

Final report (Week 8). Every number comes from a saved file; result_to_run_index.md links each result to its run. Completed work and proposed work are kept in separate sections.

## Summary
- Federated training without pooling data (FedAvg, one client per user, 36 clients) reached test pooled macro F1 0.8739, against 0.9205 for a centralized model trained on the same users. The gap of 0.047 comes mostly from walker and electric wheelchair.
- Clients differ in how people move more than in which activities they did. Feature averages across natural clients are about 9 times more spread out than in a mixed control, and mixing the clients raised FedAvg by 0.013.
- Fine-tuning the global model on about 24 minutes of a user's own labeled data raised mean query macro F1 from 0.8740 to 0.8915 (95% bootstrap interval +0.0083 to +0.0296). 11 of 12 test users improved, and the hardest user gained the most.
- A matched phone versus watch comparison was not possible. Only 29.2% of recording pairs could be aligned, against 80% required.
- The selected FedAvg run was retrained independently in a clean copy and matched exactly: same checkpoint, same test score.

## 1. Research question
Can a federated model trained on wearable data from many users, without pooling their data, recognize six activities for new users, and does a small amount of labeled data from one user (personalization) improve it for that user?

## 2. Dataset and audit
- Dataset: HAR-PMD (Zenodo doi 10.5281/zenodo.7939223, licence CC BY 4.0).
- Cohort: watch users 61 to 120 (60 users). Users 1 to 60 have phone only and are excluded.
- Six activities, in a fixed order: still 0, walking 1, crutches 2, walker 3, manual 4, electric 5.
- Audit evidence is in the Week 1 data dictionary and the Week 2 window manifest (window_manifest.csv.gz).

## 3. Windows and exclusions
- 5 s windows, not overlapping, on a 60 Hz grid, built per continuous segment.
- Watch windows used: 51,775 train, 17,266 validation, 17,274 test (86,315 in total). The window manifest also holds phone windows for the same users, which the watch experiment does not use.
- Windows removed before the manifest, and why: every recording (2,160 raw files) was cut into continuous segments at clock jumps and at gaps over 0.2 s. The audit found 12 clock jumps and 13,557 gaps over 0.2 s, in 199 files, mostly phone files. Windows are built only inside a segment, so time inside a gap produces no window, and gaps are never filled. No window contained a non-numeric value. The gap limit of 0.2 s was chosen on training users only (coverage_by_gap_rule.csv). Per-file and per-user counts are in filter_counts.csv, exclusions.csv and counts_by_user_class.csv.
- Week 6 adds one more exclusion: windows that cross the support/query boundary, or share a raw sample row with support, were purged (231 windows in the validation and test users: 16 crossing, 215 sharing a row).

## 4. Features and preprocessing
- Watch only. 30 features per window: mean, standard deviation, minimum, maximum and RMS of linear acceleration (x, y, z) and gyroscope (x, y, z).
- StandardScaler fit on training users only, saved as scaler.json, and reused unchanged everywhere.

## 5. Participant splits
- Split by user, never by window. Sorted user IDs, permutation with seed 42: 36 train, 12 validation, 12 test users.
- User-level splits matter because windows from one person look alike. A window-level split would leak that person into the test set.
- Windows: 51,775 train, 17,266 validation, 17,274 test.

## 6. Methods
- Model: MLP 30-64-6 (2,374 parameters), trained with SGD (no momentum), batch size 64. Same model for every method.
- Centralized: all 36 training users pooled, 50 epochs. Learning rates 0.01 and 0.03 were compared on validation. Selected: lr 0.03, epoch 49 of 50, validation macro F1 0.9256.
- FedAvg (McMahan et al. 2017, Algorithm 1): each training user is a client (36 clients, 10 sampled per round, 50 rounds). A round is: send the global model, each selected client trains locally, the server averages the results weighted by client size. Local epochs 1 and 3 were compared on validation (best validation macro F1 0.8077 and 0.8667). Selected: E = 3, round 46 of 50, validation macro F1 0.8667. The learning rate 0.03 was carried over from the centralized selection and was not tuned for FedAvg.
- Mixing control: the same training windows were reassigned across the 36 clients (reassignment_manifest.csv), so a client no longer holds one person's data. See section 8.
- Compute (Apple M2, CPU, PyTorch 2.15.0, one thread): centralized 40,450 optimizer steps (39,641 to the selected epoch), 2.59 million training examples seen, 9.6 s. FedAvg 34,500 optimizer steps (31,740 to the selected round), 2.16 million examples seen, 7.2 s. Both are tiny runs, so runtime is not a meaningful comparison between methods.

## 7. Validation selection rules
- Centralized: highest validation macro F1 (Week 3 rule), over learning rates 0.01 and 0.03.
- FedAvg: highest best-round validation macro F1; a tie goes to fewer local epochs. The best round is the highest validation macro F1, and a tie keeps the earlier round.
- Personalization: highest mean validation-user query macro F1; a tie goes to no adaptation, then the smaller learning rate, then fewer epochs.
- All of these were frozen from validation users only (frozen_config.json on 2026-11-24, personalization_protocol.json in Week 6). The test users were opened after each freeze, and every access is logged in test_access_log.txt.

## 8. Main results (Week 5)
Metrics: accuracy, pooled macro F1 (all windows together) and per-user mean macro F1, with six fixed classes and zero_division = 0.

| Model | Validation macro F1 (pooled) | Test accuracy | Test macro F1 (pooled) | Test macro F1 (user mean) |
|---|---|---|---|---|
| Centralized MLP | 0.9256 | 0.9205 | 0.9205 | 0.9192 |
| FedAvg MLP (E=3) | 0.8667 | 0.8746 | 0.8739 | 0.8725 |

- On the 12 test users, FedAvg is 0.047 lower than centralized in pooled macro F1 (0.8739 against 0.9205). The validation gap is 0.059.
- Test recall by activity, centralized then FedAvg: still 0.902 and 0.905, walking 0.975 and 0.936, crutches 0.943 and 0.893, walker 0.853 and 0.735, manual 0.933 and 0.961, electric 0.916 and 0.817. FedAvg loses most on walker (-0.119) and electric (-0.099).
- Client heterogeneity: with the same settings and seed, mixed clients scored higher than natural clients, with test pooled macro F1 0.8868 against 0.8739 (+0.0129) and best validation macro F1 0.8717 against 0.8667 (+0.0050). This suggests that having each client hold one person's data costs FedAvg about one point. Heterogeneity table from Week 5 (mixing_heterogeneity_summary.csv): the class mix is almost the same across natural clients (mean class distance 0.0013, against 0.0222 for mixed clients), so clients do not differ much in how often each activity occurs. They differ in what the sensor features look like. The spread of feature values across clients is 0.212 for natural clients against 0.022 for mixed (about 9 times larger), and the average distance of a client's feature means from the overall mean is 1.120 against 0.119 (about 9 times larger). So the heterogeneity is in how different people move, not in label balance.
- This is one seed and simulated clients on one machine, so the differences are descriptive, not tested.

## 9. Personalization (Week 6)
- Setup: the first 20% of each recording is support, the rest is query, with purge rules. Each user starts from a fresh copy of the frozen FedAvg checkpoint (id fe7623c9b6c1) and fine-tunes on support only. This extends Algorithm 1 with one more local update and no averaging afterward. It is not a reproduction of the paper.
- Validation search (mean user query macro F1): none 0.8640, lr 0.001 x 1 epoch 0.8647, lr 0.01 x 1 epoch 0.8724, lr 0.01 x 3 epochs 0.8839. The last improved all 12 validation users and was frozen before any test query was scored.
- Test (12 users, query windows only): mean macro F1 0.8740 to 0.8915, mean change +0.0176 (median +0.0094), bootstrap 95% interval +0.0083 to +0.0296, 11 users improved, 1 slightly worse (user 73, -0.0008). Pooled query macro F1 0.8759 to 0.8931.
- Largest gain: user 74 (0.7014 to 0.7712), the user with the lowest baseline. Walker recall rose from 0.7226 to 0.7813 and crutches from 0.9046 to 0.9313.
- Cost: about 288 labeled windows (about 24 minutes) per user.
- These scores are not comparable with the Week 5 whole-test scores because the windows differ.

## 10. Input comparison (phone versus watch)
- The matched comparison was omitted (not run). The pairing audit failed the frozen rule: 29.2% of true pairs (103 of 353) met it, against 80% required. The devices share no clock and offsets vary by file (see pairing_audit_week7.md and alignment_audit.md).
- The two devices do record the same movement (291 of 353 real pairs, 82%, beat the control threshold), so the failure is about timing, not about the sensors.
- Consequences: no pair IDs, no matched manifest, no fusion. Week 5 watch scores are not compared with any phone score as a controlled comparison.
- An unmatched phone-only versus watch-only comparison was considered and not run, because it could not be presented as a controlled comparison.

## 11. Limitations
- One seed, simulated clients on one machine, 12 test users, a small candidate grid.
- The centralized model picked its best epoch at 49 of 50, so it may not have finished improving. The FedAvg learning rate was not tuned. Whether 0.03 or 0.01 is right for FedAvg is an open question for the supervisor.
- The FedAvg validation score moves from round to round (best 0.8667, last 0.8554), so the chosen round 46 is partly luck.
- The best personalization setting was the largest tried.
- Support and query come from the same recordings back to back, so personalization results do not show behavior on a new session.
- Watch only, six activities, one dataset.

## 12. Completed versus proposed
Completed: Weeks 1 to 6 as above, the pairing audit and its decision, and the Week 8 reproduction.
Proposed (not done): a matched phone and watch comparison (blocked by the audit), fusion, more seeds, a FedAvg learning-rate search, a larger personalization grid, a new-session test.

## 13. Reproduction (Week 8)
Tolerances were written to reproduction/reproduction_tolerances.json at 2026-12-08T12:14:17, before any comparison.

**Replay (no training).** The saved scaler and the saved central and FedAvg checkpoints were reloaded and used to predict the frozen validation and test windows (17,274 test windows). Outcome: PASS. Every metric in main_results.csv was reproduced (largest difference 1.1e-16), and the FedAvg predictions matched the saved Week 6 predictions window by window. The central model's validation predictions also matched the saved Week 3 file (pred_mlp_lr0.03.csv) on all 17,266 windows. Replayed predictions are saved in reproduction/replay/.

**Independent retrain.** The natural-client FedAvg configuration was rerun from the saved initial state (mlp_initial_state.pt), seed 42, the saved participant splits and the Week 5 settings, in a clean copy of the documented code and inputs (reproduction/clean_run/), in fresh processes. Both candidates (1 and 3 local epochs) were retrained, and the original validation rule was applied again before the test windows were scored once. Outcome: **EXACT**.
- Selected: E=3, round 46 (the same choice as Week 5: E=3, round 46).
- Checkpoint ID fe7623c9b6c1 (Week 5: fe7623c9b6c1). Checkpoint IDs identical in every round: yes.
- Best validation macro F1 0.8667 (Week 5: 0.8667). Test pooled macro F1 0.8739 (Week 5: 0.8739).
- Test predictions agree with the replay on 100.00% of windows.
- Runtime is reported, not compared: about 12 s for both candidates.

**What was retrained and what was only replayed.** Independently retrained: the Week 5 natural-client FedAvg candidates and the selected FedAvg model. Replayed only: the central MLP. Not reproduced in Week 8: the mixing control, the personalization runs (their scores are recomputed from saved predictions by week6_checks.py) and the feature pipeline from raw data (7.3 GB). One seed and one machine, so this shows the run is repeatable, not that the result holds across seeds.

## 14. Traceability
- result_to_run_index.md: each result, its numbers file, script, configuration, checkpoint, prediction file and run type.
- artifact_checksums.csv: sha256 of every file in the repository.
- REPRODUCE.md: the execution order from raw data to the final numbers.
- test_access_log.txt: every time the test windows were opened, with the script name.

## 15. Environment
Python 3.11.18, numpy 2.4.6, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.17.1, torch 2.15.0, matplotlib 3.11.2. macOS-26.5.1-arm64-arm-64bit, CPU only, one PyTorch thread. Files: environment_record.md, environment_pinned.yml, environment_full.yml.

## 16. Data and licence
HAR-PMD: Woo Y, Hwang S, Oh S, Kang M, Lee S, Kim J, Cha J, Kim KK. Human Activity Recognition Dataset for Pedestrians with Mobility Disabilities. Scientific Data 13, 211 (2026), doi 10.1038/s41597-025-06527-y. Data on Zenodo, doi 10.5281/zenodo.7939223, licence CC BY 4.0. The raw data is not redistributed in this repository. Derived window features and manifests are included with this attribution (see data_licence_note.md).
