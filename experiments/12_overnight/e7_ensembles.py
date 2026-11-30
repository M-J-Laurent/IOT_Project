"""E7: average trees with logistic regression (strong on different sessions); regularisation; feature sets; augment."""
from harness import CURRENT, HEADER, run_many

E = ("shape", "cov_h1.5", "covlag_h1.5")
H = CURRENT + ("cov_h1.5", "covlag_h1.5")


def cfg(model="et", features=E, **kw):
    return dict(features=features, gate_features=CURRENT, model=model, **kw)


if __name__ == "__main__":
    print(HEADER, flush=True)
    run_many([
        ("E logistic C=0.001", cfg("logreg:0.001")),
        ("E avg ET + logistic", cfg(["et:100,5,sqrt", "logreg:0.003"])),
        ("E avg ET300 + logistic", cfg(["et:300,3,sqrt", "logreg:0.003"])),
        ("E avg ET + logistic + MLP", cfg(["et:100,5,sqrt", "logreg:0.003", "mlp"])),
        ("H avg ET + logistic (with band+signed too)", cfg(["et:100,5,sqrt", "logreg:0.003"], features=H)),
        ("cov only (1.5 s + lag) logistic", cfg("logreg:0.003", features=("cov_h1.5", "covlag_h1.5"))),
        ("E avg ET + logistic, rotation aug x2", cfg(["et:100,5,sqrt", "logreg:0.003"], aug=2)),
        ("E logistic, rotation aug x2", cfg("logreg:0.003", aug=2)),
    ], note="E7 ensembles", smooths=(1,))
