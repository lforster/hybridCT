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
  <out>/n705v/           make_n705_variants.py: output/recalibration_40m_<base>v, uq_eval_40m_<base>v/*,
                         compare_40m_<base>v (C1..C5, V_decision.csv), config/<base>_variants
  <out>/followup/        run_followup_tests.py: output/followup_40m (T1..T6 tables and figures, diversity /
                         bias UQ runs, bias compare, registration CKA, generated configs)
  <out>/binned/<variant>/ run_uq_binned_reliability.py: output/uq_eval_40m/<variant>/binned_reliability
                         (T7..T10, F11..F13, examples/, BINNED_STATUS.md)
  <out>/truemask/        true-COT cloud-mask rerun: uq/ (output/uq_eval_40m_truemask: tables, figures,
                         binned_reliability, mask_comparison), manuscript/ (output/manuscript_40m_truemask),
                         configs/ (config/uq_eval_40m_*_truemask.yaml)
  <out>/incloud/         in-cloud recalibration rerun: recal/, uq/, uq_truemask/, compare/, release/,
                         manuscript/, case/<case dirs>, configs/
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
  python gather_results.py --stages n705v followup --tar --logs   # variant study + follow-up tests
  python gather_results.py --stages release case diversity --tar --logs   # release prep + diversity demo
  python gather_results.py --stages binned --tar --logs   # binned error-uncertainty reliability
  python gather_results.py --stages truemask --tar --logs   # true-COT cloud-mask rerun
  python gather_results.py --stages incloud --tar --logs    # in-cloud recalibration rerun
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

# stage -> list of (source glob relative to repo, destination subdir; None = basename of match;
#          "{name}" in the subdir is replaced by the basename of each match)
STAGES = {
    "deploy": [(os.path.join(MIMO, "output", "deploy_40m"), "")],
    "recal": [(os.path.join(MIMO, "output", "recalibration_40m"), "")],
    "uq": [(os.path.join(MIMO, "output", "uq_eval_40m", "*"), None)],
    "case": [(CASE_GLOB, None)],
    "compare": [(os.path.join(MIMO, "output", "compare_40m"), "")],
    "reptax": [(os.path.join(MIMO, "output", "reptax_40m", "analysis"), "analysis"),
               (os.path.join(MIMO, "output", "reptax_40m", "meta"), "meta"),
               (os.path.join(MIMO, "output", "reptax_40m", "manifest.json"), "")],
    "n705v": [(os.path.join(MIMO, "output", "recalibration_40m_*v"), None),
              (os.path.join(MIMO, "output", "uq_eval_40m_*v"), None),
              (os.path.join(MIMO, "output", "compare_40m_*v"), None),
              (os.path.join(MIMO, "config", "*_variants"), None)],
    "followup": [(os.path.join(MIMO, "output", "followup_40m"), "")],
    "diversity": [(os.path.join(MIMO, "output", "diversity_40m"), ""),
                  (os.path.join(MIMO, "config", "deployed_40m_div"), "eval_configs")],
    "release": [(os.path.join(MIMO, "output", "release_40m"), ""),
                (os.path.join(MIMO, "output", "compare_40m"), "compare_40m")],
    "investigate": [(os.path.join(MIMO, "output", "investigate_40m"), "")],
    "binned": [(os.path.join(MIMO, "output", "uq_eval_40m", f"{n}_{c}", "binned_reliability"), f"{n}_{c}")
               for n in ("single", "multi") for c in ("raw", "cal")],
    "truemask": [(os.path.join(MIMO, "output", "uq_eval_40m_truemask"), "uq"),
                 (os.path.join(MIMO, "output", "manuscript_40m_truemask"), "manuscript"),
                 (os.path.join(MIMO, "config", "uq_eval_40m_*_truemask.yaml"), "configs")],
    "incloud": [(os.path.join(MIMO, "output", "recalibration_40m_incloud"), "recal"),
                (os.path.join(MIMO, "output", "uq_eval_40m_incloud"), "uq"),
                (os.path.join(MIMO, "output", "uq_eval_40m_incloud_truemask"), "uq_truemask"),
                (os.path.join(MIMO, "output", "compare_40m_incloud"), "compare"),
                (os.path.join(MIMO, "output", "release_40m_incloud"), "release"),
                (os.path.join(MIMO, "output", "manuscript_40m_incloud"), "manuscript"),
                (CASE_GLOB.replace("uq_case_study_40m_*", "uq_case_study_40m_incloud_*"), os.path.join("case", "{name}")),
                (os.path.join(MIMO, "config", "*_incloud*.yaml"), "configs"),
                (os.path.join(MIMO, "config", "deployed_40m_incloud"), os.path.join("configs", "deployed_40m_incloud"))],
}
EXPECTED = {  # runs that should exist once the pipeline has finished (reported if missing)
    "uq": [f"{n}_{c}" for n in ("single", "multi") for c in ("raw", "cal")],
    "case": [f"uq_case_study_40m_{n}_cal_{m}" for n in ("single", "multi") for m in ("truthmask", "hullmask")],
}
EXPECTED_FILES = {  # key outputs (relative to the repo) reported in STATUS.md when missing
    "n705v": [os.path.join(MIMO, "output", "compare_40m_n705v", "V_decision.csv")],
    "followup": [os.path.join(MIMO, "output", "followup_40m", f) for f in (
        "T1_inputs.csv", "T1_clear_sky.csv", "T2_ood_scores.csv", os.path.join("diversity", "T3_diversity.csv"),
        os.path.join("bias", "T4_bias.csv"), "T5_3d_recal.csv", os.path.join("registration", "T6_registration_cka.csv"))],
    "diversity": [os.path.join(MIMO, "output", "diversity_40m", f) for f in (
        "plan.csv", "D_diversity.csv", "D_decision.csv", "DIVERSITY_STATUS.md")],
    "release": [os.path.join(MIMO, "output", "release_40m", f) for f in (
        "RELEASE_STATUS.md", "R2_test30h_inputs.csv", "R3_clouds.csv", "R3_3d_loco_summary.csv",
        "R4_ood_diagnosis_summary.csv")],
    "investigate": [os.path.join(MIMO, "output", "investigate_40m", "INVESTIGATE_STATUS.md")],
    "binned": [os.path.join(MIMO, "output", "uq_eval_40m", f"{n}_cal", "binned_reliability", "BINNED_STATUS.md")
               for n in ("single", "multi")],
    "truemask": [os.path.join(MIMO, "output", "uq_eval_40m_truemask", f) for f in (
        os.path.join("single_cal", "tables", "T1_overall.csv"), os.path.join("multi_cal", "tables", "T1_overall.csv"),
        os.path.join("single_cal", "binned_reliability", "BINNED_STATUS.md"),
        os.path.join("multi_cal", "binned_reliability", "BINNED_STATUS.md"),
        os.path.join("mask_comparison", "MASK_COMPARISON.md"))],
    "incloud": [os.path.join(MIMO, "output", f) for f in (
        os.path.join("recalibration_40m_incloud", "T_recal_params.csv"),
        os.path.join("uq_eval_40m_incloud", "single_cal", "tables", "T1_overall.csv"),
        os.path.join("uq_eval_40m_incloud", "multi_cal", "tables", "T1_overall.csv"),
        os.path.join("uq_eval_40m_incloud_truemask", "single_cal", "tables", "T1_overall.csv"),
        os.path.join("uq_eval_40m_incloud_truemask", "multi_cal", "tables", "T1_overall.csv"),
        os.path.join("uq_eval_40m_incloud_truemask", "single_cal", "binned_reliability", "BINNED_STATUS.md"),
        os.path.join("compare_40m_incloud", "C1_overall_long.csv"),
        os.path.join("release_40m_incloud", "R3_3d_loco_summary.csv"),
        os.path.join("release_40m_incloud", "R4_ood_diagnosis_summary.csv"),
        os.path.join("manuscript_40m_incloud", "uq_per_angle_skill.png"),
        os.path.join("recalibration_40m_incloud", "comparison", "RECAL_COMPARISON.md"))],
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
                sub = os.path.basename(src) if dest is None else dest.format(name=os.path.basename(src))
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
        for f in EXPECTED_FILES.get(stage, []):
            if not os.path.exists(os.path.join(args.repo, f)):
                st["missing"].append(os.path.basename(f))
                print(f"[WARN] {stage}: {f} not found (stage not run yet or failed)")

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
            f.write("\n## Failure markers (_FAILED.*)\n\n" + "".join(f"- `{p}`\n" for p in failed))
        _headline_tables(f, out)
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


def _headline_tables(f, out):
    """Small previews of the decision tables in STATUS.md (needs pandas; skipped otherwise)."""
    try:
        import pandas as pd
    except ImportError:
        return
    previews = [
        ("n705 variants: calibrated CRPS by dataset (lower is better)", "n705v/compare_40m_n705v/V_decision.csv",
         lambda d: d[d.variant.str.endswith("_cal")].pivot_table(index="variant", columns="dataset", values="CRPS")),
        ("Follow-up T1: flagged views", "followup/T1_inputs.csv",
         lambda d: d[d["flag"].astype(str) != "ok"][["dataset", "vza", "flag"]]),
        ("Follow-up T2: OOD AUROC, feature distance vs epistemic std", "followup/T2_ood_scores.csv",
         lambda d: d.pivot_table(index=["tag", "layer"], columns="dataset", values="auroc_feature")),
        ("Follow-up T3: epistemic std ratio OOD / baseline", "followup/diversity/T3_diversity.csv",
         lambda d: d.pivot_table(index="tag", columns="dataset", values="epi_ratio_to_ref")),
        ("Follow-up T4: bias by variant", "followup/bias/T4_bias.csv",
         lambda d: d.pivot_table(index="variant", columns="dataset", values="bias")),
        ("Follow-up T5: 3-D 80% coverage before / after", "followup/T5_3d_recal.csv",
         lambda d: d[[c for c in ("variant", "domain", "cov80_ens_before", "cov80_after", "CRPS_gauss_before",
                                  "CRPS_after") if c in d]]),
        ("Follow-up T6: CKA by registration height", "followup/registration/T6_registration_cka.csv",
         lambda d: d.assign(pair=d.tag_a + "~" + d.tag_b).pivot_table(index=["layer", "pair"],
                                                                     columns="height_km", values="linear_cka")),
    ]
    for title, rel, fn in previews:
        p = os.path.join(out, rel)
        if not os.path.exists(p):
            continue
        try:
            t = fn(pd.read_csv(p))
            f.write(f"\n## {title}\n\n`{rel}`\n\n```\n{t.round(3).to_string()[:6000]}\n```\n")
        except Exception as e:  # a preview must never stop the gather
            f.write(f"\n## {title}\n\npreview failed: {e!r}\n")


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
