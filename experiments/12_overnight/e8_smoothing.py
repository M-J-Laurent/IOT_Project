"""E8: average the probabilities over the last k decisions (0.1 s apart) - a live-usable "most picked" answer.
k windows add about (k-1)/2 x 0.1 s of lag. One training run per config, scored at several k."""
from harness import CURRENT, HEADER, run_many

E = ("shape", "cov_h1.5", "covlag_h1.5")

if __name__ == "__main__":
    print(HEADER, flush=True)
    run_many([
        ("current", dict(features=CURRENT)),
        ("E avg ET + logistic", dict(features=E, gate_features=CURRENT, model=["et:100,5,sqrt", "logreg:0.003"])),
        ("E avg ET + logistic aug2", dict(features=E, gate_features=CURRENT, model=["et:100,5,sqrt", "logreg:0.003"], aug=2)),
    ], note="E8 smoothing", smooths=(1, 3, 5, 10, 20))
