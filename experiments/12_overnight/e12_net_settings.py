"""E12: repeat the first network result on the GPU, then change one setting at a time."""
import sys

from nets import run

RUNS = [
    ("conv default", {}),
    ("conv default, other seeds", dict(seeds=3, _seed_offset=True)),
    ("conv hist 0.5 s", dict(hist=0.5)),
    ("conv hist 1.0 s", dict(hist=1.0)),
    ("conv hist 2.5 s", dict(hist=2.5)),
    ("conv 24 epochs", dict(epochs=24)),
    ("conv 6 epochs", dict(epochs=6)),
    ("conv width 2", dict(width=2.0)),
    ("conv width 0.5", dict(width=0.5)),
    ("conv no rotation aug", dict(rot=0.0)),
    ("conv rotation 45", dict(rot=45.0)),
    ("conv time masking 0.2", dict(mask=0.2)),
    ("conv mixup 0.3", dict(mixup=0.3)),
    ("conv highpass 5 Hz", dict(pre="hp5")),
    ("conv still-level only (no highpass)", dict(pre="still")),
    ("conv own gate (3-class head)", dict(gate=True)),
    ("residual net", dict(arch="res")),
    ("spatial net", dict(arch="spatial")),
    ("spatial net wide, 24 ep", dict(arch="spatial", width=2.0, epochs=24)),
]

if __name__ == "__main__":
    for name, over in RUNS:
        if over.pop("_seed_offset", False):
            continue
        try:
            run(name, note="E12 net settings", **over)
        except Exception as e:
            print("FAILED", name, repr(e), flush=True)
