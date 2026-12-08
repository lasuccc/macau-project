# Personalized Federated Learning for Wearable Activity Recognition (HAR-PMD)

Draft for Week 7. Every blank (three underscores) gets a number from week7_numbers.txt. Completed work and proposed work are kept in separate sections.

## 1. Research question
Can a federated model trained on wearable data from many users, without pooling their data, recognize six activities for new users, and does a small amount of labeled data from one user (personalization) improve it for that user?

## 2. Dataset and audit
- Dataset: HAR-PMD (Zenodo doi 10.5281/zenodo.7939223, licence CC BY 4.0).
- Cohort: watch users 61 to 120 (60 users). Users 1 to 60 have phone only and are excluded.
- Six activities, in a fixed order: still 0, walking 1, crutches 2, walker 3, manual 4, electric 5.
- Audit evidence is in the Week 1 data dictionary and the Week 2 window manifest (window_manifest.csv.gz).

## 3. Windows and exclusions
- 5 s windows, not overlapping, on a 60 Hz grid, built per continuous segment.
- Windows kept: ___. Windows removed and why (gaps, short segments, other status values): ___.
- Week 6 adds one more exclusion: windows that cross the support/query boundary, or share a raw sample row with support, were purged (231 windows in the validation and test users: 16 crossing, 215 sharing a row).

## 4. Features and preprocessing
- Watch only. 30 features per window: mean, standard deviation, minimum, maximum and RMS of linear acceleration (x, y, z) and gyroscope (x, y, z).
- StandardScaler fit on training users only, saved as scaler.json, and reused unchanged everywhere.

## 5. Participant splits
- Split by user, never by window. Sorted user IDs, permutation with seed 42: 36 train, 12 validation, 12 test users.
- User-level splits matter because windows from one person look alike. A window-level split would leak that person into the test set.
- Training users: ___ windows. Validation: ___. Test: ___.

## 6. Methods
- Model: MLP 30-64-6, trained with SGD (no momentum), batch size 64. Same model for every method.
- Centralized: all training windows pooled. Selected by validation macro F1: ___.
- FedAvg (McMahan et al. 2017, Algorithm 1): each training user is a client. A round is: send the global model, each client trains locally, the server averages the results weighted by client size. Local epochs E, learning rate and rounds were chosen on validation users only. Selected: E = 3, learning rate 0.03, round 46 of 50.
- Mixing control: ___ (what changed when clients were no longer natural users, from natural_vs_mixed.csv).
- Compute: ___ (parameter count 30x64+64+64x6+6 = 2,374; runtime from runtime_budget.md).

## 7. Validation selection rules
- Every choice (centralized epochs, FedAvg E, learning rate, round, personalization setting) used validation users only.
- The test users were opened once per experiment, after the settings were frozen. Every access is logged in test_access_log.txt.
- Ties go to the simpler or smaller setting.

## 8. Main results (Week 5)
- Metrics: pooled macro F1 and per-user macro F1 (six fixed classes, zero_division = 0).
- Centralized: ___. FedAvg: ___. Difference: ___.
- Client heterogeneity: ___ (from the Week 5 heterogeneity table).
- One seed and simulated clients, so differences are descriptive.

## 9. Personalization (Week 6)
- Setup: the first 20% of each recording is support, the rest is query, with purge rules. Each user starts from a fresh copy of the frozen FedAvg checkpoint and fine-tunes on support only. This extends Algorithm 1 with one more local update and no averaging afterward. It is not a reproduction of the paper.
- Validation search (mean user query macro F1): none 0.8640, lr 0.001 x 1 epoch 0.8647, lr 0.01 x 1 epoch 0.8724, lr 0.01 x 3 epochs 0.8839. The last was frozen before any test query was scored.
- Test (12 users, query windows only): mean macro F1 0.8740 to 0.8915, mean change +0.0176, bootstrap 95% interval +0.0083 to +0.0296, 11 users improved, 1 slightly worse (user 73, -0.0008).
- Largest gain: user 74 (0.7014 to 0.7712), the user with the lowest baseline. Walker recall rose 0.7226 to 0.7813. Cost: about 288 labeled windows (about 24 minutes) per user.
- These scores are not comparable with Week 5 whole-test scores because the windows differ.

## 10. Input comparison (phone versus watch)
- The matched comparison was omitted (not run). The pairing audit failed the frozen rule: 29.2% of true pairs (103 of 353) met it, against 80% required. Devices share no clock and offsets vary by file (see pairing_audit_week7.md).
- Consequences: no pair IDs, no matched manifest, no fusion. Week 5 watch scores are not compared with any phone score as a controlled comparison.
- Optional extra (only if the supervisor agrees): separate phone and watch models on the same users and split, labeled as not matched.

## 11. Limitations
- One seed, simulated clients on one machine, 12 test users, a small candidate grid.
- The best personalization setting was the largest tried.
- Support and query come from the same recordings back to back, so this does not show behavior on a new session.
- Watch only, six activities, one dataset.
- Open question for the supervisor: learning rate 0.03 or 0.01 for the federated model.

## 12. Completed versus proposed
Completed: Weeks 1 to 6 as above, pairing audit and decision.
Proposed (not done): matched phone and watch comparison, fusion, more seeds, a larger personalization grid, a new-session test.
Week 8 will add the independent retraining check of the selected FedAvg run.
