#!/usr/bin/env python
"""Union-mask vs in-cloud recalibration: side-by-side tables (run from emulator/mimo).

    python compare_recalibration.py --out output/recalibration_40m_incloud/comparison

Reads (each missing input is warned about and its table skipped):
    output/recalibration_40m{,_incloud}/T_recal_params.csv                     fitted factors per view
    output/uq_eval_40m{,_truemask}/<run>/tables/T1_overall.csv                 union fit, union / true mask
    output/uq_eval_40m_incloud{,_truemask}/<run>/tables/T1_overall.csv         in-cloud fit
    output/release_40m{,_incloud}/R3_3d_loco_summary.csv, R4_ood_diagnosis_summary.csv
    <case root>/uq_case_study_40m{,_incloud}_<label>/tables/T_case_3d_uq.csv
Writes P1_params.csv, P2_pixel_metrics.csv (+ _wide), P3_loco.csv, P4_ood.csv, P5_case3d.csv and
RECAL_COMPARISON.md.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

METRICS = ["RMSE", "bias", "cov50", "cov80", "cov90", "cov95", "ECE", "NLL", "CRPS", "width80", "std_tot", "epi_frac"]
RUNS = ("single_raw", "single_cal", "multi_raw", "multi_cal")
CASE_LABELS = ("single_cal_truthmask", "single_cal_hullmask", "multi_cal_truthmask", "multi_cal_hullmask")
CASE_ROOT = "../../reconstruction/results/wc_les_RICO_40m_80kmx80km_T_qc_30.0h"


def warn(m):
    print(f"[WARN] {m}", flush=True)


def rd(p):
    if not os.path.exists(p):
        warn(f"{p} not found; left out")
        return None
    return pd.read_csv(p)


def md(t, n=60):
    if t is None or not len(t):
        return "(not available)\n"
    t = t.head(n).copy()
    for c in t.columns:
        if pd.api.types.is_float_dtype(t[c]):
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    h = "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns) + "\n"
    return h + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in t.itertuples(index=False))


def params(union_dir, incl_dir):
    a, b = rd(os.path.join(union_dir, "T_recal_params.csv")), rd(os.path.join(incl_dir, "T_recal_params.csv"))
    if a is None or b is None:
        return None
    k = ["group", "network", "vza"]
    cols = ["t_scale", "t_spread", "N_fit", "cov80_check_before", "cov80_check_after", "NLL_check_after"]
    a = a[k + [c for c in cols if c in a]]
    b = b[k + [c for c in cols if c in b]]
    t = a.merge(b, on=k, how="outer", suffixes=("_union", "_incloud")).sort_values(["group", "vza"])
    for c in ("t_scale", "t_spread"):
        if f"{c}_union" in t and f"{c}_incloud" in t:
            t[f"{c}_ratio"] = t[f"{c}_incloud"] / t[f"{c}_union"]
    return t


def pixel_metrics(roots, datasets=None):
    """roots: {(fit, mask): root}; raw runs are read from the union-fit roots (fit = 'none')."""
    rows = []
    for (fit, mask), root in roots.items():
        for run in RUNS:
            if fit == "incloud" and run.endswith("_raw"):
                continue
            t = rd(os.path.join(root, run, "tables", "T1_overall.csv"))
            if t is None:
                continue
            t = t[t["subset"] == "cloudy"] if "subset" in t else t
            if datasets:
                t = t[t.dataset.isin(datasets)]
            for d, g in t.groupby("dataset"):
                r = {"run": run, "recal_fit": "none" if run.endswith("_raw") else fit, "analysis_mask": mask,
                     "dataset": d, "n_views": int(g.vza.nunique()) if "vza" in g else len(g)}
                r.update({m: float(g[m].mean()) for m in METRICS if m in g})
                rows.append(r)
    if not rows:
        return None, None
    t = pd.DataFrame(rows).sort_values(["analysis_mask", "dataset", "run", "recal_fit"])
    w = t.pivot_table(index=["analysis_mask", "dataset", "run"], columns="recal_fit",
                      values=[m for m in ("cov80", "cov95", "CRPS", "NLL", "ECE") if m in t]).round(3)
    w.columns = [f"{m}_{f}" for m, f in w.columns]
    return t, w.reset_index()


def two(a_path, b_path, key):
    a, b = rd(a_path), rd(b_path)
    if a is None or b is None:
        return None
    return pd.concat([a.assign(recal_fit="union"), b.assign(recal_fit="incloud")]).sort_values(key + ["recal_fit"])


def case3d(root):
    rows = []
    for l in CASE_LABELS:
        for fit, name in (("union", f"uq_case_study_40m_{l}"), ("incloud", f"uq_case_study_40m_incloud_{l}")):
            t = rd(os.path.join(root, name, "tables", "T_case_3d_uq.csv"))
            if t is not None:
                rows.append(t.assign(variant=l, recal_fit=fit))
    if not rows:
        return None
    t = pd.concat(rows)
    keep = ["variant", "recal_fit", "reference", "N_voxels", "RMSE", "CRPS", "spread_skill_ratio", "cov50", "cov80", "cov95"]
    return t[[c for c in keep if c in t]].sort_values(["variant", "reference", "recal_fit"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="output/recalibration_40m_incloud/comparison")
    p.add_argument("--recal-union", default="output/recalibration_40m")
    p.add_argument("--recal-incloud", default="output/recalibration_40m_incloud")
    p.add_argument("--uq-union", default="output/uq_eval_40m")
    p.add_argument("--uq-union-true", default="output/uq_eval_40m_truemask")
    p.add_argument("--uq-incloud", default="output/uq_eval_40m_incloud")
    p.add_argument("--uq-incloud-true", default="output/uq_eval_40m_incloud_truemask")
    p.add_argument("--release-union", default="output/release_40m")
    p.add_argument("--release-incloud", default="output/release_40m_incloud")
    p.add_argument("--case-root", default=CASE_ROOT)
    p.add_argument("--datasets", nargs="*", default=None, help="restrict P2 to these datasets")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    P1 = params(a.recal_union, a.recal_incloud)
    P2, P2w = pixel_metrics({("union", "union"): a.uq_union, ("union", "true"): a.uq_union_true,
                             ("incloud", "union"): a.uq_incloud, ("incloud", "true"): a.uq_incloud_true}, a.datasets)
    P3 = two(os.path.join(a.release_union, "R3_3d_loco_summary.csv"),
             os.path.join(a.release_incloud, "R3_3d_loco_summary.csv"), ["variant", "domain"])
    P4 = two(os.path.join(a.release_union, "R4_ood_diagnosis_summary.csv"),
             os.path.join(a.release_incloud, "R4_ood_diagnosis_summary.csv"), ["dataset"])
    P5 = case3d(a.case_root)
    for name, t in (("P1_params", P1), ("P2_pixel_metrics", P2), ("P2_pixel_metrics_wide", P2w), ("P3_loco", P3),
                    ("P4_ood", P4), ("P5_case3d", P5)):
        if t is not None:
            t.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    L = ["# Union-mask vs in-cloud recalibration\n",
         "Union fit: pixels with true or predicted COT >= 0.05. In-cloud fit: true COT >= 0.05. "
         "Raw runs are unaffected by the fit and appear once (recal_fit = none).\n",
         "## Fitted factors per view (P1)\n", md(P1 if P1 is None else P1.round(3)),
         "## Pixel-level metrics, cloudy subset, mean over views (P2)\n",
         "Analysis mask 'true' = in-cloud pixels (true COT >= 0.05); 'union' = true or predicted.\n",
         md(P2w, 80),
         "## Held-out-cloud 3-D recalibration (P3)\n",
         md(None if P3 is None else P3[[c for c in ("variant", "domain", "recal_fit", "n_clouds", "cov80_gauss_before_mean",
                                                    "cov80_after_mean", "CRPS_gauss_before_mean", "CRPS_after_mean") if c in P3]]),
         "## OOD diagnosis (P4)\n",
         md(None if P4 is None else P4[[c for c in ("dataset", "recal_fit", "epi_ratio", "auroc_feature", "auroc_epi",
                                                    "err_auroc_feature", "err_auroc_epi", "err_auroc_tot") if c in P4]]),
         "## Case-study 3-D UQ, reference cloud (P5)\n", md(P5)]
    with open(os.path.join(a.out, "RECAL_COMPARISON.md"), "w") as f:
        f.write("\n".join(L))
    print(f"[compare_recalibration] -> {os.path.join(a.out, 'RECAL_COMPARISON.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
