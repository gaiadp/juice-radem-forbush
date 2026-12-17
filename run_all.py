"""Run the whole pipeline of the report in order, scoring M1, its logistic baseline and M2 with the versioned models.

Every step is a script of `scripts/`, run with the same Python interpreter, from the repository root, in the order of
the table "Reproduce the results" of the README. The final models in `models/` are never retrained: their scripts
run with `--eval-saved`. Only the two ablations of M1 (step 12) and the analyses of `--extra` train auxiliary models,
because those are not versioned.

Usage (from the repository root, environment of environment.yml or requirements.txt):
    python run_all.py               # main pipeline: every number, table and figure of the report (~1 h)
    python run_all.py --check       # the same, then compare the outputs with the ones present before the run
    python run_all.py --extra       # + supplementary analyses of the appendices (channel choice, M1 sweep, ...)
    python run_all.py --online      # + steps that need internet (JPL Horizons, STEREO-A / Solar Orbiter / PSP data)
    python run_all.py --list        # list the steps and exit
    python run_all.py --dry-run     # print the commands, run nothing
    python run_all.py --from 15     # resume at step 15 (the steps before it must have run once)
    python run_all.py --only 21 22  # run only these steps
Prerequisite: the RADEM raw files of the ESA Planetary Science Archive in `data/raw/psa/` (scripts/download_psa.py,
free COSMOS account; see the README, section "Data"). Everything else is in the repository.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "matplotlib": "matplotlib", "yaml": "pyyaml",
            "openpyxl": "openpyxl", "cdflib": "cdflib", "pyarrow": "pyarrow", "sklearn": "scikit-learn",
            "torch": "pytorch"}
CHECKED = ["results/tables", "results/figures/main", "results/label_quiz/gold", "results/solar_mach"]


def py(script: str, *args: str) -> list[str]:
    """Command running scripts/<script> with this interpreter."""
    return [sys.executable, f"scripts/{script}", *args]


def nasa_loop() -> list[list[str]]:
    """Step 15: the NASA comparison for every catalogue written so far, except the low-threshold ones."""
    files = sorted(p for p in (ROOT / "results" / "tables").glob("candidates_*.csv") if not p.stem.endswith("_low"))
    return [py("05_nasa_comparison.py", "--candidates", p.relative_to(ROOT).as_posix()) for p in files]


def steps(no_compare: bool) -> list[tuple[str, str, str, object]]:
    """(id, group, description, commands); commands is a list of commands or a function returning one."""
    s00 = py("00_psa_to_interim.py", *(["--no-compare"] if no_compare else []))
    no_sep = ["--only-families", "drop", "asymmetry", "coherence", "quality", "b2", "--m1-version", "m1_v4_noSEP"]
    return [
        ("1", "main", "PSA files -> minute table", [s00]),
        ("2", "main", "hourly series, combined GCR channel, SEP flags", [py("01_preprocess_psa.py")]),
        ("3", "main", "expert gold set from the anonymised quiz answers", [py("18_gold_set.py")]),
        ("4", "main", "B1 catalogue (and its low-threshold version)",
         [py("02_baseline_detection.py", "--channel", "gcr"),
          py("02_baseline_detection.py", "--channel", "gcr", "--threshold", "-0.02",
             "--out", "results/tables/candidates_B1_gcr_low.csv")]),
        ("5", "main", "B0 catalogue", [py("02b_b0_catalogue.py")]),
        ("6", "main", "B2 catalogue (and its low-threshold version)",
         [py("12_b2_catalogue.py"),
          py("12_b2_catalogue.py", "--threshold", "6", "--out", "results/tables/candidates_B2_gcr_low.csv")]),
        ("7", "main", "synthetic training set (12,000 windows, 5 folds)", [py("10_build_dataset.py")]),
        ("8", "main", "thresholds of B0, B1, B2 (mirror test)", [py("11_threshold_calibration.py")]),
        ("9", "main", "the 40 window features", [py("15_m1_features.py")]),
        ("10", "main", "M1 scored with the versioned models", [py("16_train_m1.py", "--eval-saved")]),
        ("11", "main", "logistic baseline scored with the versioned models",
         [py("16_train_m1.py", "--model", "logreg", "--m1-version", "m1_v4_logreg", "--eval-saved")]),
        ("12", "main", "ablations of M1 (auxiliary models, not versioned: trained here, ~3 min)",
         [py("16_train_m1.py", "--only-families", "b2", "--m1-version", "m1_v4_b2only"),
          py("16_train_m1.py", *no_sep)]),
        ("13", "main", "M2 scored with the versioned models", [py("23_train_m2.py", "--eval-saved")]),
        ("14", "main", "catalogues of M1, LR, the two ablations and M2",
         [py("20_m1_catalogue.py", "--far", "0.5", "1"),
          *[py("20_m1_catalogue.py", "--far", "0.5", "1", "--m1-version", v)
            for v in ("m1_v4_logreg", "m1_v4_b2only", "m1_v4_noSEP")],
          py("20_m1_catalogue.py", "--far", "0.5", "1", "--detector", "M2")]),
        ("15", "main", "NASA comparison of every catalogue (~10 min)", nasa_loop),
        ("16", "main", "recall and precision on the gold set", [py("19_gold_comparison.py")]),
        ("17", "main", "B0-B2 on the same synthetic FDs as M1, McNemar test", [py("33_heldout_rules.py")]),
        ("18", "main", "summary table (Table I)", [py("21_summary_table.py")]),
        ("19", "main", "onset errors on the same gold events", [py("32_onset_paired.py")]),
        ("20", "main", "superposed epoch around the NASA predictions", [py("25_superposed_epoch.py")]),
        ("21", "main", "main figures (Fig. 1-3)", [py("30_main_figures.py")]),
        ("22", "main", "final catalogue and NASA cases (Tables III and V)", [py("35_final_catalogue.py")]),
        ("23", "main", "case figures of the appendix (Fig. 4, 5, 7)", [py("36_report_case_figures.py")]),
        ("24", "main", "expert votes counted in other ways (App. D)", [py("34_gold_schemes.py")]),
        ("E1", "extra", "choice of the channels (Sec. II, App. A)", [py("03_channel_selection.py")]),
        ("E2", "extra", "thresholds from a second false-alarm estimate", [py("14_null_thresholds.py")]),
        ("E3", "extra", "M1 hyper-parameter sweep (App. B, C; trains 25 auxiliary models)",
         [py("17_m1_hyperparams.py")]),
        ("E4", "extra", "realism of the injected FDs (App. C)", [py("22_injector_realism.py")]),
        ("E5", "extra", "distribution of the NASA lags", [py("27_nasa_lag_distribution.py")]),
        ("O1", "online", "Solar-MACH tables (App. H; JPL Horizons)", [py("37_solar_mach_tables.py")]),
        ("O2", "online", "data of the aligned spacecraft (App. H; downloads ~200 MB)", [py("31_other_instruments.py")]),
    ]


def preflight(dry_run: bool) -> bool:
    """Python version, packages, RADEM files, versioned models. Returns no_compare (RADEM_data.csv missing)."""
    if sys.version_info < (3, 10):
        sys.exit(f"Python >= 3.10 needed (the results were made with 3.14), found {sys.version.split()[0]}")
    missing = [pip for mod, pip in PACKAGES.items() if importlib.util.find_spec(mod) is None]
    if missing and not dry_run:
        sys.exit(f"missing packages: {', '.join(missing)} (conda env create -f environment.yml, "
                 f"or pip install -r requirements.txt)")
    sys.path.insert(0, str(ROOT / "src"))
    from radem_fd.config import load_config, path
    cfg = load_config()
    n_cdf = sum(1 for _ in path(cfg, "psa_dir").rglob("*.cdf")) if path(cfg, "psa_dir").exists() else 0
    if n_cdf == 0 and not dry_run:
        sys.exit(f"no RADEM files (.cdf) under {path(cfg, 'psa_dir')}: download them first with "
                 f"python scripts/download_psa.py (free ESA COSMOS account, see the README, section 'Data')")
    for m in (cfg["m1"]["version"], f"{cfg['m1']['version']}_logreg", cfg["m2"]["version"]):
        if not any((ROOT / "models" / m).glob("fold-*")) and not dry_run:
            sys.exit(f"versioned models missing in models/{m}/: use a complete clone of the repository")
    no_compare = not path(cfg, "radem_csv").exists()
    print(f"Python {sys.version.split()[0]} | {n_cdf} RADEM CDF files | versioned models found"
          + (" | RADEM_data.csv absent: step 1 runs with --no-compare" if no_compare else ""))
    return no_compare


def snapshot(out: Path) -> None:
    """SHA-256 of the output files of CHECKED (scripts/hash_outputs.py; PDF files are skipped)."""
    subprocess.run([sys.executable, "scripts/hash_outputs.py", "snapshot", str(out),
                    *[c for c in CHECKED if (ROOT / c).exists()]], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def compare(before: Path, after: Path) -> bool:
    """Print the files that changed or disappeared during the run; new files are only counted. True if none changed."""
    a, b = (json.loads(f.read_text(encoding="utf-8")) for f in (before, after))
    common = sorted(set(a) & set(b))
    changed = [k for k in common if a[k][0] != b[k][0]]
    gone = sorted(set(a) - set(b))
    print(f"identical: {len(common) - len(changed)} of the {len(common)} files present before the run "
          f"(tables, PNG figures, gold set, Solar-MACH tables; PDF files are not compared)")
    for k in changed:
        print(f"CHANGED: {k}")
    for k in gone:
        print(f"missing after the run: {k}")
    print(f"new files written by the run: {len(set(b) - set(a))}")
    return not changed and not gone


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extra", action="store_true", help="also the supplementary analyses (E1-E5)")
    ap.add_argument("--online", action="store_true", help="also the steps that need internet (O1-O2)")
    ap.add_argument("--from", dest="start", default=None, help="first step to run (e.g. 15, E1)")
    ap.add_argument("--only", nargs="+", default=None, help="run only these steps")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--check", action="store_true",
                    help="compare the outputs with the ones present before the run (the versioned ones in a clone)")
    args = ap.parse_args()

    no_compare = preflight(args.dry_run or args.list)
    groups = {"main"} | ({"extra"} if args.extra else set()) | ({"online"} if args.online else set())
    todo = [s for s in steps(no_compare) if s[1] in groups or (args.only and s[0] in args.only)]
    if args.only:
        todo = [s for s in todo if s[0] in args.only]
    if args.start:
        ids = [s[0] for s in todo]
        if args.start not in ids:
            sys.exit(f"unknown step {args.start}; steps: {' '.join(ids)}")
        todo = todo[ids.index(args.start):]
    if args.list:
        for sid, group, what, _ in steps(no_compare):
            print(f"{sid:>3}  {group:6s}  {what}")
        return

    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}
    tmp = Path(tempfile.mkdtemp(prefix="run_all_"))
    if args.check and not args.dry_run:
        snapshot(tmp / "before.json")
    t_all = time.time()
    for sid, _, what, cmds in todo:
        cmds = cmds() if callable(cmds) else cmds
        print(f"\n=== step {sid}: {what}  [{time.strftime('%H:%M:%S')}]", flush=True)
        t0 = time.time()
        for cmd in cmds:
            shown = " ".join(["python", *cmd[1:]])
            print(f"$ {shown}", flush=True)
            if args.dry_run:
                continue
            rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
            if rc != 0:
                sys.exit(f"\nstep {sid} failed (exit code {rc}): {shown}\n"
                         f"fix the problem, then resume with: python run_all.py --from {sid}"
                         + (" --extra" if args.extra else "") + (" --online" if args.online else ""))
        if not args.dry_run:
            print(f"--- step {sid} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    if args.dry_run:
        return
    print(f"\nAll {len(todo)} steps done in {(time.time() - t_all) / 60:.1f} min.")
    if args.check:
        snapshot(tmp / "after.json")
        print("\nComparison with the outputs present before the run:")
        same = compare(tmp / "before.json", tmp / "after.json")
        print("=> every output present before the run is reproduced identically" if same
              else "=> some outputs differ (listed above)")


if __name__ == "__main__":
    main()
