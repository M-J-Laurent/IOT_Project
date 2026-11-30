#!/usr/bin/env python
"""Publish data and models into your own folder under shared/ (committed to git), compressed and described.
Layout: shared/<owner>/data/<subject>/<session>/ and shared/<owner>/models/ - see shared/README.md.

  python shared/share.py data  --owner jayzs --subject jay --tags main       sessions from testing/fingerMotion/data (gzip)
  python shared/share.py data  --owner gavin --subject gavin --tags main --from app/finger_data
  python shared/share.py model --owner jayzs app/models/fingers_jay.joblib --note "baseline, session main"
  python shared/share.py list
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
OWNERS = ("jayzs", "gavin")
BIG_MB = 50  # warn above this: git keeps every version of a committed file forever (GitHub rejects files > 100 MB)


def size_mb(folder: Path) -> float:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6


def cmd_data(a):
    src_root = Path(a.source) if a.source else ROOT / "testing" / "fingerMotion" / "data"
    data = SHARED / a.owner / "data"
    for tag in a.tags.split(","):
        src = src_root / a.subject / tag
        if not src.is_dir():
            raise SystemExit(f"no such session: {src}")
        dst = data / a.subject / tag
        dst.mkdir(parents=True, exist_ok=True)
        added = 0
        for f in sorted(src.iterdir()):
            if f.suffix == ".csv":
                out, raw = dst / (f.name + ".gz"), f.read_bytes()
                # compare the CONTENTS: different Python/zlib versions compress the same bytes differently, and
                # rewriting those would make git store the whole session again
                if out.exists() and gzip.decompress(out.read_bytes()) == raw:
                    continue
                out.write_bytes(gzip.compress(raw, 9, mtime=0))
            elif f.suffix == ".json" or f.name.endswith(".csv.gz"):
                out, blob = dst / f.name, f.read_bytes()
                if out.exists() and out.read_bytes().replace(b"\r\n", b"\n") == blob.replace(b"\r\n", b"\n"):
                    continue
                out.write_bytes(blob)
            else:
                continue
            added += 1
        print(f"{a.owner}: {a.subject}/{tag}: {added} files written, folder is {size_mb(dst):.1f} MB")
    calib = src_root / a.subject / "cam_calib.json"
    if calib.exists():  # needed to re-anchor the webcam labels
        shutil.copyfile(calib, data / a.subject / "cam_calib.json")
    total = size_mb(SHARED)
    print(f"shared/ total: {total:.1f} MB" + (f"  (over {BIG_MB} MB - consider sharing only the sessions that matter)"
                                             if total > BIG_MB else ""))


def cmd_model(a):
    import joblib
    import sklearn

    src = Path(a.path)
    m = joblib.load(src)
    out = SHARED / a.owner / "models" / (a.name or src.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    meta = {k: m.get(k) for k in ("subject", "trained", "n_recordings", "n_windows", "n_features", "fs", "win", "hop", "rich", "model", "shape", "pick_one", "history")}
    meta.update(owner=a.owner, published=time.strftime("%Y-%m-%d %H:%M"), scikit_learn=sklearn.__version__,
                python=sys.version.split()[0], size_mb=round(out.stat().st_size / 1e6, 2), note=a.note, scores=a.score)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"published {out.relative_to(ROOT)} ({meta['size_mb']} MB, scikit-learn {sklearn.__version__})")


def cmd_list(_):
    for owner in OWNERS:
        lines = []
        for d in sorted((SHARED / owner / "data").glob("*/*")):
            if d.is_dir():
                lines.append(f"  data   {d.parent.name}/{d.name}: {len([j for j in d.glob('*.json') if j.name != 'cam_calib.json'])} recordings, {size_mb(d):.1f} MB")
        for f in sorted((SHARED / owner / "models").glob("*.joblib")):
            meta = json.loads(f.with_suffix(".json").read_text()) if f.with_suffix(".json").exists() else {}
            lines.append(f"  model  {f.name}: {meta.get('n_recordings')} recordings, sklearn {meta.get('scikit_learn')} - {meta.get('note')}")
        print(f"{owner}:" + ("\n" + "\n".join(lines) if lines else " nothing published yet"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--owner", required=True, choices=OWNERS, help="whose shared folder")
    d.add_argument("--subject", required=True, help="who performed the recordings (folder name in the data folder)")
    d.add_argument("--tags", required=True, help="comma list of session folders")
    d.add_argument("--from", dest="source", help="data folder (default: testing/fingerMotion/data)")
    d.set_defaults(fn=cmd_data)
    m = sub.add_parser("model")
    m.add_argument("path")
    m.add_argument("--owner", required=True, choices=OWNERS, help="whose shared folder")
    m.add_argument("--name", help="file name in shared/<owner>/models (default: same as the source)")
    m.add_argument("--note", default="")
    m.add_argument("--score", default="", help="how good it is, e.g. the analyze.py baseline numbers")
    m.set_defaults(fn=cmd_model)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
