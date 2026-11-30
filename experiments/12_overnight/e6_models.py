"""E6: which classifier for the "which finger" stage? Stage 1 stays the current one throughout."""
from harness import CURRENT, HEADER, run_many

E = ("shape", "cov_h1.5", "covlag_h1.5")


def cfg(model="et", **kw):
    return dict(features=E, gate_features=CURRENT, model=model, **kw)


if __name__ == "__main__":
    print(HEADER, flush=True)
    run_many([
        ("E et 100,5,sqrt (reference)", cfg()),
        ("E et 300 trees, leaf 3", cfg("et:300,3,sqrt")),
        ("E et max_features 0.2", cfg("et:100,5,0.2")),
        ("E random forest", cfg("rf")),
        ("E gradient boosting 150", cfg("hgb:150")),
        ("E logistic C=0.003", cfg("logreg:0.003")),
        ("E logistic C=0.03", cfg("logreg:0.03")),
        ("E LDA shrinkage", cfg("lda")),
        ("E small neural net (MLP)", cfg("mlp")),
        ("E SVM rbf (every 2nd window)", cfg("svm:3", subsample=2)),
    ], note="E6 models")
