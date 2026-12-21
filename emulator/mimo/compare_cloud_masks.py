#!/usr/bin/env python
"""Side-by-side cloudy-pixel metrics for the union mask and the true-COT mask.

Reads, for each configuration present under both roots,
    <root>/<config>/tables/T1_overall.csv                       (run_uq_analysis.py)
    <root>/<config>/binned_reliability/T10_binned_summary.csv   (run_uq_binned_reliability.py)
and writes to --out:
    T_mask_comparison_T1.csv       per dataset x view: union vs true RMSE, bias, r, cov80, ECE, CRPS,
                                   std_tot, epi_frac, Spearman(std, |err|) and the differences
    T_mask_comparison_binned.csv   per dataset x view: union vs true Spearman (tot/ale/epi), epi_frac,
                                   monotone RMSE and cov80 range across total-std bins
    MASK_COMPARISON.md             medians over views, plus the focus views (nadir, +/-26.1 deg)
Missing configurations or tables are skipped with a warning.

    python compare_cloud_masks.py --union-root output/uq_eval_40m --true-root output/uq_eval_40m_truemask \
        --out output/uq_eval_40m_truemask/mask_comparison
"""
import argparse
import os

import numpy as np
import pandas as pd

RUNS = ("single_cal", "multi_cal", "single_raw", "multi_raw")
T1_COLS = ["RMSE", "bias", "r", "slope", "cov80", "ECE", "CRPS", "std_tot", "epi_frac", "spearman_std_abs_err"]
T10_COLS = ["spearman_tot", "spearman_ale", "spearman_epi", "epi_frac", "monotone_rmse_tot",
            "cov80_min_tot", "cov80_max_tot", "corr_ale_epi"]
FOCUS = (0.0, -26.1, 26.1)
DATASETS = ("baseline_10.5h", "test_30h")


def _read(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    print(f"[WARN] {path} not found; skipped")
    return None


def _pair(u, t, keys, cols):
    cols = [c for c in cols if c in u.columns and c in t.columns]
    m = u[keys + cols].merge(t[keys + cols], on=keys, suffixes=("_union", "_true"), how="outer")
    for c in cols:
        m[f"{c}_diff"] = m[f"{c}_true"] - m[f"{c}_union"]
    return m, cols


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--union-root", default="output/uq_eval_40m")
    p.add_argument("--true-root", default="output/uq_eval_40m_truemask")
    p.add_argument("--out", default="output/uq_eval_40m_truemask/mask_comparison")
    p.add_argument("--runs", nargs="+", default=list(RUNS))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t1_all, t10_all = [], []
    for run in a.runs:
        u = _read(os.path.join(a.union_root, run, "tables", "T1_overall.csv"))
        t = _read(os.path.join(a.true_root, run, "tables", "T1_overall.csv"))
        if u is not None and t is not None:
            u, t = u[u.subset == "cloudy"], t[t.subset == "cloudy"]
            m, _ = _pair(u, t, ["dataset", "vza"], ["N"] + T1_COLS)
            m.insert(0, "run", run)
            t1_all.append(m)
        u = _read(os.path.join(a.union_root, run, "binned_reliability", "T10_binned_summary.csv"))
        t = _read(os.path.join(a.true_root, run, "binned_reliability", "T10_binned_summary.csv"))
        if u is not None and t is not None:
            m, _ = _pair(u, t, ["dataset", "vza"], ["N"] + T10_COLS)
            m.insert(0, "run", run)
            t10_all.append(m)
    if not t1_all and not t10_all:
        print("[WARN] no configuration has results under both roots; nothing to compare")
        return
    L = ["# Cloudy-pixel metrics: union mask vs true-COT mask", "",
         f"union: true or predicted COT >= threshold ({a.union_root}); "
         f"true: true COT >= threshold ({a.true_root}).", ""]
    if t1_all:
        t1 = pd.concat(t1_all, ignore_index=True)
        t1.to_csv(os.path.join(a.out, "T_mask_comparison_T1.csv"), index=False)
        L += ["## T1 (medians over views)", "",
              "| run | dataset | RMSE u / t | cov80 u / t | ECE u / t | CRPS u / t | epi frac u / t | rho(std,err) u / t |",
              "|---|---|---|---|---|---|---|---|"]
        for (run, ds), g in t1.groupby(["run", "dataset"], sort=False):
            md = g.median(numeric_only=True)
            f = lambda c, k=3: f"{md.get(c + '_union', np.nan):.{k}g} / {md.get(c + '_true', np.nan):.{k}g}"
            L.append(f"| {run} | {ds} | {f('RMSE')} | {f('cov80', 2)} | {f('ECE', 2)} | {f('CRPS')} | "
                     f"{f('epi_frac', 2)} | {f('spearman_std_abs_err', 2)} |")
        L += ["", "## T1 focus views", "",
              "| run | dataset | vza | RMSE u / t | cov80 u / t | ECE u / t | rho(std,err) u / t |",
              "|---|---|---|---|---|---|---|"]
        foc = t1[t1.vza.isin(FOCUS) & t1.dataset.isin(DATASETS)].sort_values(["run", "dataset", "vza"])
        for _, r in foc.iterrows():
            f = lambda c, k=3: f"{r.get(c + '_union', np.nan):.{k}g} / {r.get(c + '_true', np.nan):.{k}g}"
            L.append(f"| {r.run} | {r.dataset} | {r.vza:+.1f} | {f('RMSE')} | {f('cov80', 2)} | {f('ECE', 2)} | "
                     f"{f('spearman_std_abs_err', 2)} |")
        L.append("")
    if t10_all:
        t10 = pd.concat(t10_all, ignore_index=True)
        t10.to_csv(os.path.join(a.out, "T_mask_comparison_binned.csv"), index=False)
        L += ["## Binned reliability (T10)", "",
              "| run | dataset | vza | rho tot u / t | rho ale u / t | rho epi u / t | epi frac u / t | cov80 range (tot bins) u / t |",
              "|---|---|---|---|---|---|---|---|"]
        sel = t10[t10.dataset.isin(DATASETS)].sort_values(["run", "dataset", "vza"])
        for (run, ds), g in sel.groupby(["run", "dataset"], sort=False):
            rows = [("median", g.median(numeric_only=True))] + [(f"{r.vza:+.1f}", r) for _, r in g.iterrows()
                                                               if r.vza in FOCUS]
            for lab, r in rows:
                f = lambda c, k=2: f"{r.get(c + '_union', np.nan):.{k}g} / {r.get(c + '_true', np.nan):.{k}g}"
                rng = lambda s: f"{r.get('cov80_min_tot_' + s, np.nan):.2f}-{r.get('cov80_max_tot_' + s, np.nan):.2f}"
                L.append(f"| {run} | {ds} | {lab} | {f('spearman_tot')} | {f('spearman_ale')} | {f('spearman_epi')} | "
                         f"{f('epi_frac')} | {rng('union')} / {rng('true')} |")
        L.append("")
    with open(os.path.join(a.out, "MASK_COMPARISON.md"), "w") as fo:
        fo.write("\n".join(L) + "\n")
    print(f"[compare] -> {a.out}")


if __name__ == "__main__":
    main()
