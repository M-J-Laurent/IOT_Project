"""E10: (a) average only the finger probabilities (negative k); (b) does leaving some sessions out of TRAINING help?"""
from harness import CURRENT, HEADER, run_many

E = ("shape", "cov_h1.5", "covlag_h1.5")
NEW = dict(features=E, gate_features=CURRENT, model=["et:100,5,sqrt", "logreg:0.003"])

if __name__ == "__main__":
    print(HEADER, flush=True)
    run_many([("new, finger-only averaging", NEW)], note="E10a", smooths=(-3, -5, -10))
    run_many([
        ("new, never train on main (old range/timing)", dict(NEW, train_tags=("day2", "day3", "day4", "day5"))),
        ("new, never train on day4/day5 (hand sets)", dict(NEW, train_tags=("main", "day2", "day3"))),
        ("new, never train on day3", dict(NEW, train_tags=("main", "day2", "day4", "day5"))),
    ], note="E10b training sessions")
