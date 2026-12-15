"""SHA-256 of the output files of the pipeline, to check that a code change leaves the results unchanged.

Run the scripts touched by the change, snapshot their outputs before and after, compare. PDF files are skipped
(matplotlib writes the creation date into them: the PNG of the same figure is compared instead).

Usage (from the repo root):
    python scripts/hash_outputs.py snapshot before.json results/tables data/processed/synthetic_v4 models/m1_v4
    ... change the code, rerun the scripts ...
    python scripts/hash_outputs.py snapshot after.json results/tables data/processed/synthetic_v4 models/m1_v4
    python scripts/hash_outputs.py compare before.json after.json
    python scripts/hash_outputs.py compare before.json after.json --map results/figures/old=results/figures/main
Output: JSON {relative path: [sha256, size, mtime]}; compare prints the identical / changed / missing files and
        exits with 1 if a file present in both snapshots changed.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

EXTENSIONS = {".csv", ".parquet", ".png", ".joblib", ".pt", ".pkl", ".yaml", ".json", ".txt"}


def sha256(f: Path) -> str:
    """SHA-256 of a file, read by blocks."""
    h = hashlib.sha256()
    with f.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files_under(paths: list[str]) -> list[Path]:
    """Files with an output extension under the given files or folders (recursive)."""
    out = []
    for p in map(Path, paths):
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in EXTENSIONS]
        else:
            print(f"warning: {p} does not exist", file=sys.stderr)
    return sorted(set(out))


def snapshot(out: Path, paths: list[str]) -> None:
    """Hash every output file under `paths` and write the JSON snapshot."""
    t0 = time.time()
    snap = {f.as_posix(): [sha256(f), f.stat().st_size, time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))]
            for f in files_under(paths)}
    out.write_text(json.dumps(snap, indent=1), encoding="utf-8")
    print(f"{len(snap)} files -> {out}  [{time.time() - t0:.0f} s]")


def compare(a_file: Path, b_file: Path, mapping: list[str]) -> int:
    """Compare two snapshots; `mapping` = OLD=NEW path prefixes renamed between them. Returns the exit code."""
    a = json.loads(a_file.read_text(encoding="utf-8"))
    b = json.loads(b_file.read_text(encoding="utf-8"))
    for m in mapping:
        old, new = m.split("=", 1)
        a = {(new + k[len(old):] if k.startswith(old) else k): v for k, v in a.items()}
    common = sorted(set(a) & set(b))
    same = [k for k in common if a[k][0] == b[k][0]]
    changed = [k for k in common if a[k][0] != b[k][0]]
    print(f"identical: {len(same)} / {len(common)} files present in both snapshots")
    for k in changed:
        print(f"CHANGED   {k}  ({a[k][1]} -> {b[k][1]} bytes; {a[k][2]} -> {b[k][2]})")
    for k in sorted(set(a) - set(b)):
        print(f"only before: {k}")
    for k in sorted(set(b) - set(a)):
        print(f"only after:  {k}")
    print("RESULT: identical" if not changed else f"RESULT: {len(changed)} files changed")
    return 1 if changed else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("out")
    s.add_argument("paths", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--map", nargs="*", default=[], help="OLD=NEW path prefixes (outputs moved between the runs)")
    args = ap.parse_args()
    if args.cmd == "snapshot":
        snapshot(Path(args.out), args.paths)
    else:
        sys.exit(compare(Path(args.before), Path(args.after), args.map))


if __name__ == "__main__":
    main()
