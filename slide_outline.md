# Slide outline (about 12 slides)

1. Title: Personalized federated learning for wearable activity recognition (HAR-PMD)
2. Question and why it matters: learn from many users without pooling their data; does a little personal data help?
3. Data: HAR-PMD, 60 watch users, six activities, 5 s windows, 30 features
4. Why splits are by user: one person's windows look alike; 36 / 12 / 12 users
5. Models and methods: MLP 30-64-6; centralized versus FedAvg (one round explained in one picture)
6. How settings were chosen: validation only, test opened once, access log
7. Main result: centralized versus FedAvg (pooled and per-user macro F1)
8. Client heterogeneity: natural users versus mixed clients
9. Personalization setup: support and query, purge rules, fresh copy per user
10. Personalization result: personalization_change_plot.png, 11 of 12 users up, who gained most
11. Phone versus watch: pairing audit result (29.2% against 80%), why the matched comparison was omitted
12. Limits and what is next: one seed, simulated clients, open questions; Week 8 reproduction

Speaker notes to prepare for each slide: the file that holds the number (result-to-run index starts here).
Questions to be ready for: What did federation change? What shows heterogeneity? Which users benefited? Was pairing reliable? What can one seed and simulated clients not show?

## Source file for each slide
3. Data: split_manifest.csv, window_manifest.csv.gz, features_watch.csv.gz
4. User-level splits: split_manifest.csv, evaluation_contract.json
5. Models and methods: baseline_config.json, week5_config.json, frozen_config.json
6. How settings were chosen: frozen_config.json, personalization_protocol.json, test_access_log.txt
7. Main result: main_results.csv, selected_central.pt, selected_fedavg.pt
8. Client heterogeneity: natural_vs_mixed.csv, mixing_heterogeneity_summary.csv, reassignment_manifest.csv
9. Personalization setup: support_query_manifest.csv, support_query_checks.txt, personalization_protocol.json
10. Personalization result: personalization_test_results.csv, personalization_test_summary.csv, personalization_change_plot.png, predictions_test_query.csv
11. Phone versus watch: alignment_audit.md, pairing_audit_week7.md
12. Limits and next steps: report_draft.md section 11, week6_checks.txt
