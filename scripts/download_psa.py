"""Download the ESA PSA raw RADEM files (science `sc` + housekeeping `hk`, CDF) from the PSA HTTP archive.

Usage (from the repo root):
    python scripts/download_psa.py                                 # config `period`: warmup_start -> end
    python scripts/download_psa.py --start 2024-11-15 --end 2026-12-31
    python scripts/download_psa.py --dry-run                       # only list what the archive has
Source: config `psa.download_url` (PSA archive, data_raw collection), latest version of each day.
Output: data/raw/psa/archive/juice_radem/data_raw/<phase>/<kind>/<YYYYMM>/*.cdf (same layout as the archive,
        read by scripts/00_psa_to_interim.py); results/tables/psa_download.csv (one row per file + status).
Files already present are skipped: if the download stops, run the same command again.
Only the Python standard library is used for the download (works on Windows without wget).
"""
import argparse
import sys
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.psa_download import KINDS, day_ranges, download_file, find_remote  # noqa: E402


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=cfg["period"]["warmup_start"], help="first day (default: period.warmup_start)")
    ap.add_argument("--end", default=cfg["period"]["end"], help="last day (default: period.end)")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--dry-run", action="store_true", help="list the available files, download nothing")
    args = ap.parse_args()

    base = cfg["psa"]["download_url"]
    root = path(cfg, "psa_dir") / "archive" / "juice_radem" / "data_raw"
    print(f"Listing {base} for {args.start} -> {args.end} ...")
    try:
        remote = find_remote(base, args.start, args.end, args.kinds)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{e.url}: HTTP {e.code} {e.reason}. Open this address in a browser: if it does not "
                         "show a file list there either, the archive is not reachable from this network.")
    if remote.empty:
        raise SystemExit("no file found in the archive for this period")

    for kind, g in remote.groupby("kind"):
        days = pd.date_range(args.start, min(pd.Timestamp(args.end), g["day"].max()), freq="D")
        missing = sorted(set(days) - set(g["day"]))
        print(f"  {kind}: {len(g)} days, {g['day'].min():%d/%m/%Y} -> {g['day'].max():%d/%m/%Y}; "
              f"phases {g['phase'].value_counts().to_dict()}")
        print(f"      missing days: {', '.join(day_ranges(missing)) or 'none'}")
    if args.dry_run:
        return

    status = {}
    with ThreadPoolExecutor(args.workers) as ex:
        jobs = {ex.submit(download_file, r.url, root / r.rel): i for i, r in remote.iterrows()}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                status[jobs[job]] = job.result()
            except Exception as e:  # noqa: BLE001  any failure is reported and the file can be retried
                status[jobs[job]] = f"failed: {e}"
            if n % 50 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} files")
    remote["status"] = pd.Series(status)
    out = path(cfg, "tables_dir") / "psa_download.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    remote.drop(columns="url").to_csv(out, index=False)

    counts = remote["status"].where(~remote["status"].str.startswith("failed"), "failed").value_counts()
    print(f"Done: {counts.to_dict()} -> {root}")
    print(f"Table: {out}")
    if counts.get("failed", 0):
        print("Some files failed (see the table): run the same command again, existing files are skipped.")
        sys.exit(1)
    print("Next: python scripts/00_psa_to_interim.py")


if __name__ == "__main__":
    main()
