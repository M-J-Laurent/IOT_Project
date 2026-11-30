# 05: does leaving out unusable takes help?

jay `main` and `day2`; train on one, test on the other, mean of both directions. Takes removed from training: `main`: 4 of 70 takes (finger 1, finger+hand 3); `day2`: 15 of 82 takes (finger 4, finger+hand 6, gesture 2, hand 3). Regenerate: `python experiments/05_take_quality/run.py`.

| | stage 1 balanced accuracy | mean finger F1 | exact finger set | amount-of-motion correlation |
|---|---|---|---|---|
| **tested on every take of the held-out session** | | | | |
| train on all takes | 0.618 | 0.451 | 0.217 | 0.584 |
| train without unusable takes | 0.644 | 0.428 | 0.200 | 0.580 |
| control: same number removed at random (mean ± sd, 5 draws) | 0.620 ± 0.021 | 0.423 ± 0.018 | 0.212 ± 0.008 | 0.561 ± 0.017 |
| **a different exam, not comparable with the rows above** | | | | |
| train without unusable, TEST filtered too | 0.645 | 0.434 | 0.186 | 0.612 |
