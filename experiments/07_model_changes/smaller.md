# 07 follow-up: a smaller model

Size and time measured for the six forests trained on jay main + day2 + day3 (one CPU thread).

## choosing (jay main <-> day2)

| trees / min leaf | file MB | ms per decision | mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |
|---|---|---|---|---|---|---|---|
| 200 / 5 | 76.1 | 76 | **0.485** | 35% | 14% | 42% | 0.63 |
| 100 / 5 | 38.0 | 38 | **0.483** | 35% | 14% | 41% | 0.63 |
| 100 / 20 | 15.3 | 38 | **0.468** | 34% | 13% | 45% | 0.59 |
| 50 / 20 | 7.6 | 20 | **0.471** | 34% | 13% | 46% | 0.59 |

## confirm: jay day3

| trees / min leaf | file MB | ms per decision | mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |
|---|---|---|---|---|---|---|---|
| 200 / 5 | 76.1 | 76 | **0.535** | 53% | 8% | 16% | 0.88 |
| 100 / 5 | 38.0 | 38 | **0.539** | 54% | 8% | 17% | 0.87 |
| 100 / 20 | 15.3 | 38 | **0.519** | 51% | 8% | 16% | 0.88 |
| 50 / 20 | 7.6 | 20 | **0.518** | 51% | 8% | 16% | 0.88 |

## confirm: gavin 3 mounts

| trees / min leaf | file MB | ms per decision | mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |
|---|---|---|---|---|---|---|---|
| 200 / 5 | 76.1 | 76 | **0.449** | 46% | 9% | 8% | 0.91 |
| 100 / 5 | 38.0 | 38 | **0.444** | 46% | 9% | 8% | 0.91 |
| 100 / 20 | 15.3 | 38 | **0.421** | 44% | 9% | 9% | 0.91 |
| 50 / 20 | 7.6 | 20 | **0.410** | 43% | 9% | 9% | 0.91 |
