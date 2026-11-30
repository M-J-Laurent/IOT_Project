# E16: the app implementation, checked

- Live predictor vs offline features on replayed recordings: stage 1 agrees 99.1%, finger set 99.1% (1227 windows).
- Time per prediction: median 12.8 ms, 95th percentile 15.5 ms (budget 100 ms).

## Unseen session, through the app's predictor (mean of main, day2, day3)

| model | mean finger F1 | exact finger set | names the right finger (when it names any) | still flagged |
|---|---|---|---|---|
| current app design | 0.461 | 40% | 49% | 26% |
| candidate (mix) | 0.577 | 48% | 76% | 26% |

## The three live runs through the app's predictor, scored against the instruction

| model | asked finger among those named (single-finger windows) | instructions whose most-picked answer includes the asked finger | most-picked answer is exactly it | hand only: finger reported | still: reported | index+hand: names index |
|---|---|---|---|---|---|---|
| current default (trees5) | 20% (th 5% in 15% mi 2% ri 52% pi 28%) | 2/15 | 2/15 | 20% | 2% | 85% |
| candidate (mix) | 47% (th 50% in 90% mi 0% ri 48% pi 47%) | 7/15 | 7/15 | 20% | 2% | 83% |

- current default (trees5): thumb->ring, pinky->ring, ring->-, middle->ring, index->-, index->-, pinky->pinky, middle->pinky, thumb->pinky, ring->pinky, middle->ring, thumb->ring, ring->ring, index->ring, pinky->ring
- candidate (mix): thumb->thumb, pinky->thumb, ring->ring, middle->ring, index->-, index->index, pinky->pinky, middle->index, thumb->pinky, ring->pinky, middle->index, thumb->thumb, ring->ring, index->index, pinky->index
