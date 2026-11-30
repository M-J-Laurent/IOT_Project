#!/usr/bin/env python
"""Put the data and models worth sharing into shared/ (committed to git), compressed and described.

  python shared/share.py data --subject jay --tags main          copy sessions from testing/fingerMotion/data (gzip)
  python shared/share.py data --subject gavin --tags main --from app/finger_data
  python shared/share.py model app/models/fingers_jay.joblib --note "baseline, session main" [--score "..."]
  python shared/share.py list

Your working folders (testing/fingerMotion/data, app/finger_data, app/models) stay gitignored: only what you
publish here is shared. The partner uses it with e.g.
  python app/train_fingers.py --subject jay --data shared/data
  python app/glovesense.py live --fingers trained --finger-model shared/models/fingers_jay.joblib
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

SHARED = Path(__file__).resolve().parent
ROOT = SHARED.parent
BIG_MB = 50  # warn above this: git keeps every version of a committed file forever (GitHub rejects files > 100 MB)


def size_mb(folder: Path) -> float:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6


def cmd_data(a):
    src_root = Path(a.source) if a.source else ROOT / "testing" / "fingerMotion" / "data"
    for tag in a.tags.split(","):
        src = src_root / a.subject / tag
        if not src.is_dir():
            raise SystemExit(f"no such session: {src}")
        dst = SHARED / "data" / a.subject / tag
        dst.mkdir(parents=True, exist_ok=True)
        added = 0
        for f in sorted(src.iterdir()):
            if f.suffix == ".csv":
                out = dst / (f.name + ".gz")
                blob = gzip.compress(f.read_bytes(), 9, mtime=0)  # mtime=0: re-publishing doesn't change the file
            elif f.suffix == ".json" or f.name.endswith(".csv.gz"):
                out, blob = dst / f.name, f.read_bytes()
            else:
                continue
            if not out.exists() or out.read_bytes() != blob:
                out.write_bytes(blob)
                added += 1
        print(f"{a.subject}/{tag}: {added} files written, folder is {size_mb(dst):.1f} MB")
    calib = src_root / a.subject / "cam_calib.json"
    if calib.exists():  # needed to re-anchor the webcam labels
        shutil.copyfile(calib, SHARED / "data" / a.subject / "cam_calib.json")
    total = size_mb(SHARED / "data")
    print(f"shared/data total: {total:.1f} MB" + (f"  (over {BIG_MB} MB - consider sharing only the sessions that matter)"
                                                  if total > BIG_MB else ""))


def cmd_model(a):
    import joblib
    import sklearn

    src = Path(a.path)
    m = joblib.load(src)
    out = SHARED / "models" / (a.name or src.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    meta = {k: m.get(k) for k in ("subject", "trained", "n_recordings", "n_windows", "n_features", "fs", "win", "hop", "rich")}
    meta.update(published=time.strftime("%Y-%m-%d %H:%M"), scikit_learn=sklearn.__version__,
                python=sys.version.split()[0], size_mb=round(out.stat().st_size / 1e6, 2), note=a.note, scores=a.score)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"published {out.relative_to(ROOT)} ({meta['size_mb']} MB, scikit-learn {sklearn.__version__})")


def cmd_list(_):
    for d in sorted((SHARED / "data").glob("*/*")):
        if d.is_dir():
            print(f"data   {d.parent.name}/{d.name}: {len(list(d.glob('*.json')))} recordings, {size_mb(d):.1f} MB")
    for f in sorted((SHARED / "models").glob("*.joblib")):
        meta = json.loads(f.with_suffix(".json").read_text()) if f.with_suffix(".json").exists() else {}
        print(f"model  {f.name}: {meta.get('n_recordings')} recordings, sklearn {meta.get('scikit_learn')} - {meta.get('note')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--subject", required=True)
    d.add_argument("--tags", required=True, help="comma list of session folders")
    d.add_argument("--from", dest="source", help="data folder (default: testing/fingerMotion/data)")
    d.set_defaults(fn=cmd_data)
    m = sub.add_parser("model")
    m.add_argument("path")
    m.add_argument("--name", help="file name in shared/models (default: same as the source)")
    m.add_argument("--note", default="")
    m.add_argument("--score", default="", help="how good it is, e.g. the analyze.py baseline numbers")
    m.set_defaults(fn=cmd_model)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
