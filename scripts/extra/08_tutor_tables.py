"""Step 8: the tutors' tables in clean form, for the comparison with our gold set AFTER the blind labelling.


Usage (from the repo root):  python scripts/extra/08_tutor_tables.py
Input : Adel's matching table and the backward catalogue (config paths `tutors_matching_xlsx`,
        `tutors_catalogue_xlsx`; private, not in the repository: data/README.md), the NASA lists (`nasa_dir`)
        for the full activity_id
Output: config `tutors.matching_out`, `tutors.catalogue_out` (Parquet, data/processed/, not versioned);
        columns in src/radem_fd/tutors.py

The output files contain the tutors' labels: do not open them before the blind labelling. This script
prints only counts of rows and of joins.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from radem_fd import tutors  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.io import load_nasa_predictions  # noqa: E402


def main():
    """The tutors' matching table and FD catalogue, linked to the NASA list, as Parquet files (config `tutors`)."""
    cfg = load_config()
    out_cfg = cfg["tutors"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # date fixes of the NASA lists are reported by scripts/05
        nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    tables = {
        "matching": (tutors.load_matching(path(cfg, "tutors_matching_xlsx"), nasa), out_cfg["matching_out"]),
        "catalogue": (tutors.load_catalogue(path(cfg, "tutors_catalogue_xlsx"), nasa), out_cfg["catalogue_out"]),
    }
    for name, (tab, rel) in tables.items():
        out = Path(rel) if Path(rel).is_absolute() else REPO_ROOT / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tab.to_parquet(out)
        print(f"{name}: {len(tab)} rows, {tab['activity_id'].notna().sum()} with a NASA activity_id -> {out}")


if __name__ == "__main__":
    main()
