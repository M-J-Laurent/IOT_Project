"""E3: which version of the between-axis features works best, alone-added to the current features?"""
from harness import CURRENT, HEADER, build_cache, evaluate

if __name__ == "__main__":
    new = ["cov8", "cov3", "cov_white", "cov_long", "cov_short", "cov_lag", "cross"]
    build_cache(new)
    print(HEADER)
    for name in new:
        evaluate(f"current + {name}", dict(features=CURRENT + (name,)), note="E3 cov variants")
    for combo in (("cov", "cov_long"), ("cov", "cov_short"), ("cov", "cross"), ("cov", "cov_white"), ("cov8", "cov_long"),
                  ("cov", "cov_long", "cov_short")):
        evaluate("current + " + " + ".join(combo), dict(features=CURRENT + combo), note="E3 cov combos")
