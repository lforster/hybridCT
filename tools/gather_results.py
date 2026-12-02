#!/usr/bin/env python3
"""Collect the tables, figures and small metadata from the 40 m post / case / compare / reptax runs.

Copies results into one directory (and optionally a .tar.gz), keeping each run's relative layout:

  <out>/deploy/          output/deploy_40m              leaderboards, T_sweep_selected, F_sweep_summary
  <out>/recal/           output/recalibration_40m       T_recal_params, R1/R2 figures
  <out>/uq/<variant>/    output/uq_eval_40m/*           tables/, figures/ (single/multi x raw/cal)
  <out>/case/<name>/     reconstruction/results/.../uq_case_study_40m_*   tables/, figures/
  <out>/compare/         output/compare_40m             C1..C5 tables, F_compare_vs_vza
  <out>/reptax/          output/reptax_40m/{analysis,meta,manifest.json}  summary F_rep_*/T_rep_*,
                         per-analysis CSVs, generated configs
  <out>/logs/            logs/*.out (with --logs)

Only result-type files are copied (csv tex json yaml txt md pdf png svg jpg); caches, bundles,
checkpoints, NetCDF and .npz are listed in MANIFEST.csv but not copied. Large files above --max-mb
are skipped. Missing runs are reported with a [WARN] and skipped.

Also writes:
  MANIFEST.csv   every file found: stage, source, dest, size, copied / reason
  STATUS.md      per stage: files found, figures, tables, missing runs, Rep_Taxonomy failure markers

Usage (repository root, any environment with Python 3):
  python gather_results.py                       # -> results_40m_<YYYYmmdd_HHMM>/
  python gather_results.py --out ~/hct_results --tar --logs
  python gather_results.py --stages compare reptax --dry-run
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import os
import shutil
import sys
import tarfile

ROOT = os.path.dirname(os.path.abspath(__file__))
MIMO = os.path.join("emulator", "mimo")
CASE_GLOB = os.path.join("reconstruction", "results", "wc_les_RICO_40m_80kmx80km_T_qc_*h", "uq_case_study_40m_*")

# stage -> list of (source glob relative to repo, destination subdir; None = basename of match)
STAGES = {
    "deploy": [(os.path.join(MIMO, "output", "deploy_40m"), "")],
    "recal": [(os.path.join(MIMO, "output", "recalibration_40m"), "")],
    "uq": [(os.path.join(MIMO, "output", "uq_eval_40m", "*"), None)],
    "case": [(CASE_GLOB, None)],
    "compare": [(os.path.join(MIMO, "output", "compare_40m"), "")],
    "reptax": [(os.path.join(MIMO, "output", "reptax_40m", "analysis"), "analysis"),
               (os.path.join(MIMO, "output", "reptax_40m", "meta"), "meta"),
               (os.path.join(MIMO, "output", "reptax_40m", "manifest.json"), "")],
}
EXPECTED = {  # runs that should exist once the pipeline has finished (reported if missing)
    "uq": [f"{n}_{c}" for n in ("single", "multi") for c in ("raw", "cal")],
    "case": [f"uq_case_study_40m_{n}_cal_{m}" for n in ("single", "multi") for m in ("truthmask", "hullmask")],
}
KEEP = {".csv", ".tex", ".json", ".yaml", ".yml", ".txt", ".md", ".pdf", ".png", ".svg", ".jpg", ".jpeg"}
FIG = {".pdf", ".png", ".svg", ".jpg", ".jpeg"}
TAB = {".csv", ".tex"}
SKIP_DIRS = {"__pycache__", "cache", "caches", "bundles", "embeddings", "work", ".ipynb_checkpoints"}


def _walk(src):
    if os.path.isfile(src):
        yield src, os.path.basename(src)
        return
    for d, subdirs, files in os.walk(src):
        subdirs[:] = sorted(s for s in subdirs if s not in SKIP_DIRS)
        for f in sorted(files):
            p = os.path.join(d, f)
            yield p, os.path.relpath(p, src)


def gather(args):
    out = os.path.abspath(os.path.expanduser(args.out))
    rows, status = [], {}
    for stage in args.stages:
        st = status.setdefault(stage, {"found": 0, "copied": 0, "fig": 0, "tab": 0, "runs": [],
                                       "missing": [], "failed": [], "bytes": 0})
        for pattern, dest in STAGES[stage]:
            matches = sorted(glob.glob(os.path.join(args.repo, pattern)))
            if not matches:
                print(f"[WARN] {stage}: nothing at {pattern}; skipped")
                st["missing"].append(pattern)
                continue
            for src in matches:
                sub = os.path.basename(src) if dest is None else dest
                if dest is None:
                    st["runs"].append(sub)
                for p, rel in _walk(src):
                    ext = os.path.splitext(p)[1].lower()
                    size = os.path.getsize(p)
                    base = os.path.basename(p)
                    st["found"] += 1
                    if base.startswith("_FAILED."):
                        st["failed"].append(os.path.relpath(p, args.repo))
                    to = os.path.join(out, stage, sub, rel) if sub else os.path.join(out, stage, rel)
                    if ext not in KEEP:
                        why = "not a result file type"
                    elif size > args.max_mb * 2 ** 20:
                        why = f"larger than {args.max_mb} MB"
                    elif base.startswith(("_DONE.", "_RUNNING.")) or "/.done/" in p:
                        why = "resume marker"
                    else:
                        why = ""
                    if not why:
                        if not args.dry_run:
                            os.makedirs(os.path.dirname(to), exist_ok=True)
                            shutil.copy2(p, to)
                        st["copied"] += 1
                        st["bytes"] += size
                        st["fig"] += ext in FIG
                        st["tab"] += ext in TAB
                    rows.append({"stage": stage, "source": os.path.relpath(p, args.repo),
                                 "dest": os.path.relpath(to, out) if not why else "", "bytes": size,
                                 "copied": int(not why), "reason": why})
        for name in EXPECTED.get(stage, []):
            if name not in st["runs"]:
                st["missing"].append(name)
                print(f"[WARN] {stage}: expected run {name} not found")

    if args.logs:
        st = status.setdefault("logs", {"found": 0, "copied": 0, "fig": 0, "tab": 0, "runs": [],
                                        "missing": [], "failed": [], "bytes": 0})
        for p in sorted(glob.glob(os.path.join(args.repo, "logs", "mimo40_*.out"))):
            to = os.path.join(out, "logs", os.path.basename(p))
            if not args.dry_run:
                os.makedirs(os.path.dirname(to), exist_ok=True)
                shutil.copy2(p, to)
            st["found"] += 1; st["copied"] += 1; st["bytes"] += os.path.getsize(p)
            rows.append({"stage": "logs", "source": os.path.relpath(p, args.repo),
                         "dest": os.path.relpath(to, out), "bytes": os.path.getsize(p), "copied": 1, "reason": ""})

    if args.dry_run:
        for s, st in status.items():
            print(f"[dry-run] {s:8s} {st['copied']:5d} of {st['found']:5d} files "
                  f"({st['fig']} figures, {st['tab']} tables, {st['bytes'] / 2 ** 20:.1f} MB)")
        return 0

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "MANIFEST.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "source", "dest", "bytes", "copied", "reason"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "STATUS.md"), "w") as f:
        f.write(f"# HybridCT 40 m results\n\nGathered {dt.datetime.now():%Y-%m-%d %H:%M} from `{args.repo}`.\n\n")
        f.write("| stage | runs | files copied / found | figures | tables | MB | missing | failure markers |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for s, st in status.items():
            f.write(f"| {s} | {', '.join(st['runs']) or '-'} | {st['copied']} / {st['found']} | {st['fig']} | "
                    f"{st['tab']} | {st['bytes'] / 2 ** 20:.1f} | {', '.join(st['missing']) or '-'} | "
                    f"{len(st['failed'])} |\n")
        failed = [p for st in status.values() for p in st["failed"]]
        if failed:
            f.write("\n## Rep_Taxonomy units with failure markers\n\n" + "".join(f"- `{p}`\n" for p in failed))
        figs = [r["dest"] for r in rows if r["copied"] and os.path.splitext(r["dest"])[1].lower() in FIG]
        if figs:
            f.write("\n## Figures\n\n" + "".join(f"- `{p}`\n" for p in figs))
    print(f"[gather] {sum(st['copied'] for st in status.values())} files -> {out}")
    print(f"[gather] see {os.path.join(out, 'STATUS.md')} and MANIFEST.csv")
    if args.tar:
        tgz = out.rstrip("/") + ".tar.gz"
        with tarfile.open(tgz, "w:gz") as t:
            t.add(out, arcname=os.path.basename(out))
        print(f"[gather] {tgz} ({os.path.getsize(tgz) / 2 ** 20:.1f} MB)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=ROOT, help="HybridCT repository root (default: this script's directory)")
    ap.add_argument("--out", default=f"results_40m_{dt.datetime.now():%Y%m%d_%H%M}")
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--max-mb", type=float, default=50.0, help="skip single files larger than this")
    ap.add_argument("--logs", action="store_true", help="also copy logs/mimo40_*.out")
    ap.add_argument("--tar", action="store_true", help="also write <out>.tar.gz")
    ap.add_argument("--dry-run", action="store_true", help="only count what would be copied")
    args = ap.parse_args()
    args.repo = os.path.abspath(os.path.expanduser(args.repo))
    return gather(args)


if __name__ == "__main__":
    sys.exit(main())
