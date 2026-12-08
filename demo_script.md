# Offline demo: what to run and what to say (about 8 minutes)

Before the talk: turn Wi-Fi off, then run `python week8_demo.py --pause`. It needs no network. Press Enter to move to each part.
Keep these open in Preview as backups: personalization_change_plot.png, confusion_test_central_vs_fedavg.png, fedavg_candidates_validation.png.
The demo opens the test windows once and records it in test_access_log.txt. That is expected, because every setting was frozen long ago.

## Part 1. Data and the user-level split
Say: "60 watch users, 36 train, 12 validation, 12 test. Each person is in exactly one split. One person's windows look alike, so a window-level split would put the same person in training and test, and the score would be too high."

## Part 2. Saved preprocessing and models
Say: "The scaler was fitted on the 36 training users only. Both models load from files whose checksums were recorded at the freeze."

## Part 3. Held-out predictions
Say: "These windows come from a test user the models never saw. The raw features go through the saved scaler, then each model predicts." Point at one mistake and say which activity it confused.
Tip: `python week8_demo.py --pause --user 74` shows the test user the global model handled worst.

## Part 4. Main results
- Central MLP 0.9205, FedAvg 0.8739 (test pooled macro F1). FedAvg is 0.047 lower, mostly on walker (0.853 to 0.735) and electric (0.916 to 0.817).
- Mixed clients scored 0.8868, natural clients 0.8739: having one person per client costs about a point.
- Personalization: 0.8740 to 0.8915 on query windows, 11 of 12 users improved.
- Week 8 retrain: say the outcome printed (EXACT expected).

## Part 5. One FedAvg round, live
Say: "The server picks 10 of the 36 clients. Each trains its own copy for 3 epochs on its own windows. The server averages the 10 models, weighting each by its number of windows. Only weights move; the windows stay on the client." Then: "The checkpoint ID matches the saved round 1, so this is the real run, recomputed."

## Part 6. Validation versus testing
Say: "Validation users chose every setting: learning rate, local epochs, round, personalization setting. Test users were opened only after each freeze. The log shows every opening."

## Part 7. What a simulation cannot show
Read the four lines. Add: "A real deployment would also need to deal with clients that drop out, unlabeled data and privacy attacks on the shared weights."

## Answers to the presentation questions
- **What did federation change?** Training without pooling cost 0.047 pooled macro F1 on test users (0.9205 to 0.8739), mostly on walker and electric wheelchair.
- **What shows client heterogeneity?** Each client is one person. Their class mix is almost the same (class distance 0.0013), but their feature averages are about 9 times more spread out than in the mixed control (0.212 against 0.022). Mixing the clients raised the test score by 0.013.
- **Who benefited from personalization?** 11 of 12 test users. The biggest gain was user 74 (0.7014 to 0.7712), the user with the lowest starting score. Walker recall rose from 0.7226 to 0.7813. The cost is about 24 minutes of labeled data per user.
- **Was input pairing reliable?** No. Only 29.2% of phone and watch pairs (103 of 353) met the rule, against 80% needed. The devices record the same movement but share no clock, so the matched comparison was omitted.
- **What can and cannot be concluded from one seed and simulated clients?** The run repeats exactly (Week 8 retrain), so the numbers are not luck of the machine. They could still change with another seed or another split, and a laptop simulation says nothing about network delay, dropouts or privacy.
