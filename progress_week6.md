# Week 6 progress

## Support and query sets (support_query_checks.txt)
- Support share: 0.201 of windows (support 6900, query 27409, purged 231)
- Purged: 16 cross the boundary, 215 share a raw row with support
- Users missing an activity in support: 0
- Support per user: about 288 windows (about 24 minutes)

## Validation search (personalization_validation_search.csv)
- none: 0.8640
- lr 0.001, 1 epoch: 0.8647
- lr 0.01, 1 epoch: 0.8724
- lr 0.01, 3 epochs: 0.8839
- Selected (frozen before test): lr0.01_E3

## Test users, query windows only (personalization_test_summary.csv)
- Mean baseline macro F1: 0.8740
- Mean adapted macro F1: 0.8915
- Mean user change: +0.0176 (bootstrap 95% interval +0.0083 to +0.0296)
- Users improved 11, worse 1, tied 0

## Checks
- week6_checks.txt all PASS: yes
- Test accessed only after the freeze (test_access_log.txt): yes
- Did any test information influence a decision before this experiment: no (the lr 0.03 vs 0.01 question is open with the supervisor; if it changes a setting after seeing test results, label the findings exploratory)

## Open questions for the supervisor
- Is learning rate 0.03 or 0.01 the right one for the federated model?
- Should I test a larger adaptation setting than lr 0.01 for 3 epochs, since it was the best and the largest on the grid?
