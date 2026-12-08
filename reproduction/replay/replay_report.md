# Week 8 replay (saved checkpoints, no training)

Run 2026-12-08T12:14:23. Tolerances frozen 2026-12-08T12:14:17. Outcome: **PASS**.

- PASS  every file listed in frozen_config.json is unchanged since the Week 5 freeze  (8 files)
- PASS  selected_fedavg.pt holds the same weights as candidate_E3_best.pt  (checkpoint id fe7623c9b6c1)
- PASS  selected_central.pt holds the same weights as mlp_selected.pt  (checkpoint id a569b796f300)
- PASS  the FedAvg checkpoint ID matches the one recorded at the freeze  (fe7623c9b6c1)
- PASS  Central MLP, validation: same windows and users as Week 5  (17266 windows, 12 users)
- PASS  FedAvg MLP (E=3), validation: same windows and users as Week 5  (17266 windows, 12 users)
- PASS  Central MLP, test: same windows and users as Week 5  (17274 windows, 12 users)
- PASS  FedAvg MLP (E=3), test: same windows and users as Week 5  (17274 windows, 12 users)
- PASS  every replayed metric matches main_results.csv (accuracy, pooled and per-user macro F1, six recalls)  (max difference 1.1e-16)
- PASS  every replayed per-user macro F1 matches per_user_metrics.csv  (max difference 1.1e-16)
- PASS  FedAvg test predictions are identical to the saved Week 6 baseline predictions (test query windows)  (13706 windows, 0 differ)
- PASS  FedAvg validation predictions are identical to the saved Week 6 'none' predictions (validation query windows)  (13703 windows, 0 differ)
- INFO  central validation predictions agree with the Week 3 file pred_mlp_lr0.03.csv on 100.0000% of 17266 windows (that file was written by train_mlp.py; it matches only if it holds the selected epoch)

Predictions saved in replay_predictions_validation.csv and replay_predictions_test.csv (one row per window).
