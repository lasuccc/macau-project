# Week 7 pairing audit: record of evidence and decision

Source of every number below: alignment_audit.md (Week 2, training users only, rule frozen before validation or test users were looked at).

## 1. Device clocks and timestamp units
- Each file stores `Time` in seconds since that recording started. There is no shared clock between phone and watch.
- Setting both first readings to zero is not evidence of alignment, so it was not used.

## 2. Recording boundaries
- 14 true pairs were skipped because of timestamp resets or missing files. 353 true pairs and 353 control pairs were used.
- After the estimated offset, the median overlap of the two recordings was 597.5 s.

## 3. Activity labels and participant identities
- Pairs were formed from the same user, activity and environment, so labels and identities agree by construction.
- That agreement says nothing about timing. Similar labels or row numbers do not establish synchronization.

## 4. Alignment rule and tolerances (fixed beforehand)
- The offset between each phone file and watch file was estimated from the 0.1 s gyroscope-magnitude envelope (cross-correlation, lags up to +/-30 s).
- Control pairs: the phone of one user against the watch of a different training user, same activity and environment.
- A true pair passes if its peak correlation is at least the 95th percentile of the control pairs (0.119) and its offset is at most 1.0 s.
- Pairing is accepted only if at least 80% of true training pairs pass.

## 5. Evidence
- Median peak correlation: true pairs 0.340, control pairs 0.056. 291 of 353 true pairs (82%) beat the control threshold, so the two devices do record the same movement.
- Only 103 of 353 true pairs (29.2%) also had an offset within 1 s. The rest were off by 1 to 3 s (71), 3 to 10 s (113) or 10 to 30 s (4).
- Control pairs passing: 0.6%.
- Median peak correlation by activity: electric 0.62, walking 0.52, crutches 0.35, walker 0.26, manual 0.07.

## 6. Decision
Pairing failed the frozen 80% rule (29.2%). The offset changes from file to file and cannot be trusted at window level.
- No pair IDs were created and there is no matched-window manifest.
- The matched phone versus watch comparison is omitted. Retraining the centralized and federated MLPs on a shared matched intersection was not run.
- Fusion is unavailable.
- The main watch experiment (Weeks 3 to 6) is unchanged. Its scores are not compared with any phone score as a controlled input comparison.

## 7. Limits
The envelope resolution is 0.1 s, the audit used training users only, and phone position (hand, pocket, bag) varies by user and weakens the match with the wrist-worn watch. An estimate-then-pair method would be a different procedure and would need its own validation.
