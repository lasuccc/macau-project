# Dataset licence and what this repository shares

**Dataset.** HAR-PMD (Human Activity Recognition for Pedestrians with Mobility Disabilities), on Zenodo, doi 10.5281/zenodo.7939223.

**Paper.** Woo Y, Hwang S, Oh S, Kang M, Lee S, Kim J, Cha J, Kim KK. Human Activity Recognition Dataset for Pedestrians with Mobility Disabilities. Scientific Data 13, 211 (2026). doi 10.1038/s41597-025-06527-y.

**Licence.** The Zenodo record states that the dataset is shared under Creative Commons Attribution 4.0 International (CC BY 4.0). Sharing and adapting the data is allowed if the source is credited, the licence is named, and changes are indicated.

**Not in this repository.** The raw recordings (data_publish.zip, 7.3 GB). Anyone reproducing the work downloads them from Zenodo (README.md has the command).

**In this repository, derived from HAR-PMD.** Window features (features_watch.csv.gz, and features_phone.csv.gz if present), the window manifest, the split manifest and the support/query manifest. Changes from the original data: the watch signals of users 61 to 120 were cut into continuous segments, resampled to a 60 Hz grid, cut into 5 s windows, and summarized as 30 features (mean, standard deviation, minimum, maximum and RMS of linear acceleration and gyroscope on each axis). These files are shared under CC BY 4.0 with the credit above.

**Checked on.** Week 8, against the Zenodo record. Check the record again before a public release in case the terms change.

**Scope.** This note covers HAR-PMD only. The WISDM work is a separate package with its own licence check.
