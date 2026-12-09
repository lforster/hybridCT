#!/usr/bin/env python
"""Manuscript figure + table: skill and 80 % coverage stratified by patch cloud regime.

Reads T3_stratified.csv written by run_uq_analysis.py for the calibrated single- and
multi-angle runs (no new computation) and writes
  <out>/uq_stratified.png|pdf   coverage and fit slope vs patch COT range / cloud fraction / COT std
  <out>/T_stratified_summary.csv  median over the nine views (and min-max) per stratum
Missing inputs are skipped with a warning.

  python make_fig_stratified.py --uq-root output/uq_eval_40m --out output/manuscript_40m
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRAT = (("cot_range_patch", "Patch COT range", True),
         ("cloud_fraction_patch", "Patch cloud fraction", False),
         ("cot_std_patch", "Patch COT std", True))
RUNS = (("single_cal", "Single-angle", "#1f77b4"), ("multi_cal", "Multi-angle", "#d62728"))
SETS = (("baseline_10.5h", "10.5 h validation half", "-"), ("test_30h", "30 h scene (held out)", "--"))


def summarize(t3):
    g = t3.groupby(["dataset", "stratifier", "bin"])
    return g.agg(centre=("centre", "median"), N=("N", "sum"), n_views=("vza", "nunique"),
                 RMSE=("RMSE", "median"), bias=("bias", "median"), slope=("slope", "median"),
                 intercept=("intercept", "median"), r=("r", "median"), cov80=("cov80", "median"),
                 cov80_min=("cov80", "min"), cov80_max=("cov80", "max"), ECE=("ECE", "median"),
                 std_med=("std_med", "median"), std_iqr=("std_iqr", "median"),
                 epi_frac=("epi_frac", "median")).reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uq-root", default="output/uq_eval_40m")
    p.add_argument("--out", default="output/manuscript_40m")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summ = {}
    for run, _, _ in RUNS:
        f = os.path.join(a.uq_root, run, "tables", "T3_stratified.csv")
        if not os.path.exists(f):
            print(f"[WARN] {f} not found; {run} skipped")
            continue
        s = summarize(pd.read_csv(f))
        s.insert(0, "run", run)
        summ[run] = s
    if not summ:
        print("[WARN] no T3_stratified.csv found; nothing to do")
        return
    pd.concat(summ.values()).to_csv(os.path.join(a.out, "T_stratified_summary.csv"), index=False)

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True, sharey="row")
    for c, (var, label, logx) in enumerate(STRAT):
        for run, rlab, col in RUNS:
            if run not in summ:
                continue
            for ds, dlab, ls in SETS:
                e = summ[run][(summ[run].dataset == ds) & (summ[run].stratifier == var)].sort_values("bin")
                if e.empty:
                    continue
                x = np.maximum(e.centre, 1e-3) if logx else e.centre
                axs[0, c].plot(x, e.cov80, ls, marker="o", ms=3.5, color=col, label=f"{rlab}, {dlab}")
                if ds == "baseline_10.5h":
                    axs[0, c].fill_between(x, e.cov80_min, e.cov80_max, color=col, alpha=0.12, lw=0)
                axs[1, c].plot(x, e.slope, ls, marker="o", ms=3.5, color=col)
        axs[0, c].axhline(0.8, color="0.5", lw=0.8, ls=":")
        axs[1, c].axhline(1.0, color="0.5", lw=0.8, ls=":")
        axs[0, c].set_title(f"({'abc'[c]}) {label}")
        axs[1, c].set_title(f"({'def'[c]}) {label}")
        axs[1, c].set_xlabel(f"{label} (bin median)")
        for r in range(2):
            if logx:
                axs[r, c].set_xscale("log")
    axs[0, 0].set_ylabel("80% interval coverage")
    axs[1, 0].set_ylabel("Slope of predicted vs. true COT")
    axs[0, 0].set_ylim(0.45, 1.02)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"uq_stratified.{ext}"), dpi=300)
    print(f"[done] {a.out}/uq_stratified.png, T_stratified_summary.csv")


if __name__ == "__main__":
    main()
