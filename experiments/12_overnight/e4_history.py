"""E4: how much past signal should the between-axis features see, and with which bands / lags?
Also: are the old features still needed beside them?"""
from harness import CURRENT, HEADER, build_cache, evaluate

if __name__ == "__main__":
    new = ["cov_h0.75", "cov_h1.5", "cov_h2", "cov_h3", "cov8_h1", "cov8_h1.5", "covlag_h1", "covlag_h1.5"]
    build_cache(new)
    print(HEADER)
    for name in new:
        evaluate(f"current + {name}", dict(features=CURRENT + (name,)), note="E4 history")
    for combo in (("signed", "shape", "cov_long"), ("shape", "cov_long"), ("signed", "cov_long"),
                  ("signed", "shape", "cov8_h1", "covlag_h1")):
        evaluate(" + ".join(combo), dict(features=combo), note="E4 which old features are needed")
    evaluate("current + cov8_h1 + covlag_h1", dict(features=CURRENT + ("cov8_h1", "covlag_h1")), note="E4 combo")
