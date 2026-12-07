# Week 6 interpretation (one page, about 400 words)

Write short plain sentences in your own words. Use personalization_test_results.csv, personalization_test_summary.csv,
personalization_validation_search.csv, personalization_per_class_recall_test.csv and personalization_change_plot.png.
Quote numbers from those files. Delete these prompts when you are done.

1. What was tested: a user gives a small amount of labeled data (the first 20 percent of each recording), the global FedAvg model is fine-tuned on it for that user alone, and it is scored on that user's later windows.
2. How this extends the FedAvg paper: Algorithm 1 has each client run local SGD on its own data and then averages. Here the last global model gets one more local training step on the user's support windows, and nothing is averaged afterward. It is supervised local fine-tuning, not a reproduction of the paper.
3. Which setting won on validation users, and by how much over no adaptation? Say it was frozen before any test query was scored.
4. Result on the 12 test users: mean baseline, mean adapted, mean change, the bootstrap interval, and how many users went up, down or stayed the same.
5. Who improved and who got worse? Name them. Say what they have in common (low baseline score, missing activity in support, support size).
6. Cost: how many labeled windows (and minutes) each user had to provide. Was the gain worth it? Any activity missing from a user's support?
7. Which activities gained recall (personalization_per_class_recall_test.csv)?
8. Honesty line: these query-only scores cannot be compared with the Week 5 whole-test scores, because the windows are different. State whether any test information influenced a decision before this experiment. If it did, label the findings exploratory.
9. Limits: 12 test users, one seed, a bounded candidate set, support and query come from the same recordings back to back.
