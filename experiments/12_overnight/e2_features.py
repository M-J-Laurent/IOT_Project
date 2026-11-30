"""E2: richer features. cov = per-band 6x6 covariance between the axes (log-matrix); rocket = random filters."""
from harness import CURRENT, HEADER, build_cache, evaluate

if __name__ == "__main__":
    build_cache(["cov", "rocket"])
    print(HEADER)
    for name, feats in (("cov only", ("cov",)),
                        ("rocket only", ("rocket",)),
                        ("current + cov", CURRENT + ("cov",)),
                        ("current + rocket", CURRENT + ("rocket",)),
                        ("current + cov + rocket", CURRENT + ("cov", "rocket")),
                        ("signed + shape + cov", ("signed", "shape", "cov")),
                        ("signed + cov + rocket", ("signed", "cov", "rocket"))):
        evaluate(name, dict(features=feats), note="E2 features")
