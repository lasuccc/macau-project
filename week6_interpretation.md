# Week 6 interpretation

**What I tested.** For each validation and test user, the first 20 percent of every recording was support (labeled data the user hands over) and the later part was query (the exam). Each user's model started as a fresh copy of the frozen Week 5 FedAvg checkpoint (3 local epochs, round 46) and trained on that user's support windows only. I scored the global model and the adapted model on the same query windows. This extends FedAvg Algorithm 1: ClientUpdate is local SGD, and here the final global model gets one more local update with no averaging afterward. It gives a personal model per user. It is not a reproduction of the paper.

**Choice made on validation.** I compared no adaptation with three settings on the 12 validation users. Mean query macro F1 was 0.8640 for none, 0.8647 for lr 0.001 x 1 epoch, 0.8724 for lr 0.01 x 1 epoch and 0.8839 for lr 0.01 x 3 epochs. The last setting improved all 12 users. It was frozen before any test query was scored (see test_access_log.txt and week6_checks.txt).

**Result on the 12 test users (query windows only).** Mean macro F1 went from 0.8740 to 0.8915. The mean change is +0.0176 (median +0.0094), with a bootstrap 95% interval of +0.0083 to +0.0296. 11 users improved and 1 got slightly worse (user 73, -0.0008). Pooled query macro F1 went from 0.8759 to 0.8931.

**Who gained.** User 74 gained the most (0.7014 to 0.7712, +0.0698). It had the lowest baseline. Users 97, 104 and 69 gained +0.0381, +0.0279 and +0.0215. Users who already scored above 0.93 (62, 73, 106, 119) changed by less than 0.01, so there is little room left to gain. No user was missing an activity in support.

**Which activities.** Walker recall rose from 0.7226 to 0.7813 (+0.0587) and crutches from 0.9046 to 0.9313 (+0.0267). Still gained +0.0131. Manual was unchanged and electric moved by -0.0013.

**Cost.** Each user supplied about 288 labeled windows, which is about 24 minutes of labeled recording. The gain is modest (under 2 points of macro F1 on average), so whether it is worth 24 minutes of labeling depends on the use. The benefit is concentrated in users the global model handles worst.

**Honesty notes.** These query-only scores cannot be compared with the Week 5 whole-test scores, because the windows are different. The Week 5 checkpoint was selected on validation before any test score existed, and the Week 6 choice was frozen from validation only, so test information did not influence the earlier decisions. One item is open: the supervisor has not yet answered whether the federated learning rate should be 0.03 or 0.01. If that changes a setting after seeing test results, the findings must be labeled exploratory.

**Limits.** Only 12 test users, one seed, and a small candidate set. The best setting (lr 0.01, 3 epochs) is the largest one I tried, so a bigger setting might do better. I did not test that. Support and query come from the same recordings back to back, so this does not show how well it works on a brand new recording session.
