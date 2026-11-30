"""E5: let the old features decide IF a finger moves and richer ones decide WHICH; add rotation augmentation."""
from harness import CURRENT, HEADER, run_many

H = CURRENT + ("cov_h1.5",)
HL = CURRENT + ("cov_h1.5", "covlag_h1.5")

if __name__ == "__main__":
    print(HEADER, flush=True)
    run_many([
        ("current (for the new onset score)", dict(features=CURRENT)),
        ("A: all stages current+cov_h1.5", dict(features=H)),
        ("B: all stages +cov_h1.5 +covlag_h1.5", dict(features=HL)),
        ("C: gate current | fingers +cov_h1.5", dict(features=H, gate_features=CURRENT)),
        ("D: gate current | fingers +cov_h1.5+lag", dict(features=HL, gate_features=CURRENT)),
        ("E: gate current | fingers cov_h1.5 + covlag + shape", dict(features=("shape", "cov_h1.5", "covlag_h1.5"), gate_features=CURRENT)),
        ("F: current + cov_h1 (1 s)", dict(features=CURRENT + ("cov_long",))),
        ("G: C + rotation augmentation x2", dict(features=H, gate_features=CURRENT, aug=2)),
    ], note="E5 gate split")
