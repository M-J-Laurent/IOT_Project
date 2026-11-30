# 10 follow-up: a stricter confidence cut-off chosen from training data only

Cut-off from training hand-only takes (each predicted by a model that did not see it). Applied to unseen data.

## app model design

| model | hand-only flagged (want LOW) | finger while hand moves detected (want high) | still flagged (want low) |
|---|---|---|---|
| as the model decides by itself (mean) | 48% | 96% | 13% |
| cut-off aimed at 20% hand-only (mean) | 17% | 77% | 2% |
| cut-off aimed at 30% hand-only (mean) | 30% | 92% | 6% |
| day4: as the model decides by itself | 37% | 94% | 12% |
| day4: cut-off aimed at 20% hand-only | 17% | 71% | 2% |
| day4: cut-off aimed at 30% hand-only | 25% | 87% | 7% |
| day5: as the model decides by itself | 59% | 99% | 14% |
| day5: cut-off aimed at 20% hand-only | 16% | 83% | 2% |
| day5: cut-off aimed at 30% hand-only | 36% | 97% | 6% |

Cut-offs: day4 20% -> 0.69, 30% -> 0.57; day5 20% -> 0.74, 30% -> 0.60

Cost when the hand is still (test `day3`, trained on main + day2 + day4 + day5):

| setting | finger movement detected | still flagged |
|---|---|---|
| as the model decides by itself | 91% | 15% |
| cut-off aimed at 20% hand-only | 80% | 7% |
| cut-off aimed at 30% hand-only | 87% | 13% |

## app model design + slow features in stage 1

| model | hand-only flagged (want LOW) | finger while hand moves detected (want high) | still flagged (want low) |
|---|---|---|---|
| as the model decides by itself (mean) | 43% | 97% | 7% |
| cut-off aimed at 20% hand-only (mean) | 17% | 81% | 3% |
| cut-off aimed at 30% hand-only (mean) | 28% | 91% | 4% |
| day4: as the model decides by itself | 28% | 94% | 7% |
| day4: cut-off aimed at 20% hand-only | 14% | 71% | 3% |
| day4: cut-off aimed at 30% hand-only | 19% | 85% | 5% |
| day5: as the model decides by itself | 58% | 100% | 8% |
| day5: cut-off aimed at 20% hand-only | 20% | 91% | 2% |
| day5: cut-off aimed at 30% hand-only | 37% | 97% | 4% |

Cut-offs: day4 20% -> 0.66, 30% -> 0.58; day5 20% -> 0.71, 30% -> 0.60

Cost when the hand is still (test `day3`, trained on main + day2 + day4 + day5):

| setting | finger movement detected | still flagged |
|---|---|---|
| as the model decides by itself | 92% | 16% |
| cut-off aimed at 20% hand-only | 85% | 10% |
| cut-off aimed at 30% hand-only | 89% | 14% |
