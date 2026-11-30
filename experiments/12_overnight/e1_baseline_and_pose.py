"""E1: the current model on the harness, how noisy the numbers are (seeds), and does pose drift explain the live
failure? Compare feature sets that depend more or less on the pose recorded in the still start."""
from harness import CURRENT, HEADER, build_cache, evaluate

if __name__ == "__main__":
    build_cache(["band", "signed", "shape", "signed_nomean", "signed_rel", "signed_hp", "signed_trail"])
    print(HEADER)
    for seed in (0, 1, 2):
        evaluate(f"current (seed {seed})", dict(features=CURRENT, seed=seed), note="E1 noise")
    for name, feats in (("no gravity-mean features", ("band", "signed_nomean", "shape")),
                        ("only std+correlations of signed", ("band", "signed_rel", "shape")),
                        ("signed from high-passed signal", ("band", "signed_hp", "shape")),
                        ("signed vs trailing 3 s median", ("band", "signed_trail", "shape")),
                        ("band + shape only", ("band", "shape")),
                        ("band only", ("band",))):
        evaluate(name, dict(features=feats), note="E1 pose dependence")
