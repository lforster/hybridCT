#!/usr/bin/env python
"""Manuscript UQ figures from any run tree (union-fit or in-cloud recalibration, union or true-COT mask).

    python make_fig_manuscript_uq.py --uq-root output/uq_eval_40m_incloud_truemask \
        --raw-root output/uq_eval_40m_truemask --compare-dir output/compare_40m_incloud \
        --release-dir output/release_40m_incloud \
        --case-dir ../../reconstruction/results/wc_les_RICO_40m_80kmx80km_T_qc_30.0h/uq_case_study_40m_incloud_single_cal_hullmask \
        --out output/manuscript_40m_incloud

Writes (PNG, 300 dpi) plus figdata.json with every plotted value (for the editable PowerPoint):
    uq_per_angle_skill.png        per-angle cloudy-pixel RMSE and 80 % coverage (cal runs; U-Net reference from C1)
    uq_coverage_calibration.png   empirical vs nominal coverage, raw and calibrated, averaged over views
    uq_3d_propagation.png         case-study vertical profiles + x-z slice (case-study figures)
    uq_loco_3d_calibration.png    held-out-cloud 3-D recalibration (R3_3d_loco.csv, truth support)
    uq_ood_detection.png          OOD diagnosis summary (R4_ood_diagnosis_summary.csv)
T1 tables are read from <root>/<run>/tables/T1_overall.csv (subset 'cloudy'), so the analysis mask is
whatever the run tree used. Any missing input skips its figure with a warning.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402

COL = {"single_raw": "#9ecae1", "single_cal": "#1f77b4", "multi_raw": "#fdae6b", "multi_cal": "#e6550d", "unet": "#444444"}
LBL = {"single_cal": "Single-angle MIMO (cal.)", "multi_cal": "Multi-angle MIMO (cal.)",
       "single_raw": "Single-angle MIMO (raw)", "multi_raw": "Multi-angle MIMO (raw)", "unet": "U-Net (trained on 30 h)"}
DS = [("baseline_10.5h", "10.5 h validation half (ID)"), ("test_30h", "30 h scene (held out)"),
      ("AOD0_WIND05", "AOD 0, wind 5 m/s (OOD)")]
UNET = "unet_primary (trained on 30h)"
LEVELS = [0.5, 0.8, 0.9, 0.95]
VAR3D = [("single_cal_truthmask", "Single, truth mask"), ("single_cal_hullmask", "Single, hull mask"),
         ("multi_cal_truthmask", "Multi, truth mask"), ("multi_cal_hullmask", "Multi, hull mask")]
VC = ["#1f77b4", "#9ecae1", "#e6550d", "#fdae6b"]
OOD_NAMES = {"AOD0_WIND05": "AOD 0,\nwind 5", "SZA20": "SZA 20", "SZA30": "SZA 30", "SZA50": "SZA 50", "test_30h": "30 h scene"}
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


def warn(m):
    print(f"[WARN] {m}", flush=True)


def _r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def load_t1(root, run):
    p = os.path.join(root, run, "tables", "T1_overall.csv")
    if not os.path.exists(p):
        warn(f"{p} not found; {run} left out")
        return None
    t = pd.read_csv(p)
    return t[t["subset"] == "cloudy"] if "subset" in t else t


def unet_ref(compare_dir):
    p = os.path.join(compare_dir or "", "C1_overall_long.csv")
    if not compare_dir or not os.path.exists(p):
        return None
    c = pd.read_csv(p)
    c = c[(c.get("subset", "cloudy") == "cloudy") & (c["variant"] == UNET)]
    return c if len(c) else None


def fig_per_angle(T, U, out, J):
    runs = [r for r in ("single_cal", "multi_cal") if T.get(r) is not None]
    if not runs:
        warn("per-angle figure: no calibrated T1 tables; skipped")
        return
    V = sorted(set().union(*[set(T[r].vza.dropna().round(1)) for r in runs]))
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
    J["per_angle"] = {"vza": [float(v) for v in V], "panels": []}
    for j, (d, title) in enumerate(DS):
        pj = {"dataset": title, "rmse": {}, "cov80": {}}
        series = [(r, T[r]) for r in runs] + ([("unet", U)] if U is not None else [])
        for r, t in series:
            s = t[t.dataset == d].assign(v=lambda x: x.vza.round(1)).groupby("v")[["RMSE", "cov80"]].mean().reindex(V)
            if s.RMSE.notna().sum() == 0:
                continue
            ax[0, j].plot(V, s.RMSE, "o-", ms=3, color=COL[r], label=LBL[r])
            pj["rmse"][LBL[r]] = [_r(x, 2) for x in s.RMSE]
            if r != "unet":
                ax[1, j].plot(V, s.cov80, "o-", ms=3, color=COL[r])
                pj["cov80"][LBL[r]] = [_r(x) for x in s.cov80]
        lo, hi = ax[0, j].get_ylim()
        if pj["rmse"] and lo > 0 and hi / lo > 4:          # log only when the range spans enough for ticks
            ax[0, j].set_yscale("log")
            ax[0, j].yaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f"{v:g}"))
            ax[0, j].yaxis.set_minor_formatter(mt.FuncFormatter(lambda v, p: f"{v:g}" if f"{v:g}"[0] in "25" else ""))
        ax[0, j].set_title(f"({'abc'[j]}) {title}", fontsize=8)
        ax[1, j].axhline(0.8, ls="--", c="gray", lw=0.8)
        ax[1, j].set_ylim(0, 1)
        ax[1, j].set_xlabel("View zenith angle (deg)")
        ax[1, j].set_title(f"({'def'[j]})", fontsize=8, loc="left")
        J["per_angle"]["panels"].append(pj)
    ax[0, 0].set_ylabel("Cloudy-pixel COT RMSE")
    ax[1, 0].set_ylabel("80% interval coverage")
    ax[0, 1].legend(fontsize=6.5, frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "uq_per_angle_skill.png"), dpi=300)
    plt.close(fig)


def fig_coverage(T, out, J):
    runs = [r for r in ("single_raw", "single_cal", "multi_raw", "multi_cal") if T.get(r) is not None]
    if not runs:
        warn("coverage figure: no T1 tables; skipped")
        return
    fig, ax = plt.subplots(1, 2, figsize=(6, 2.9))
    J["coverage"] = {"nominal": LEVELS, "panels": []}
    for j, (d, title) in enumerate(DS[:2]):
        pj = {"dataset": title, "series": {}}
        ax[j].plot([0.4, 1], [0.4, 1], c="gray", lw=0.8)
        for r in runs:
            s = T[r][T[r].dataset == d]
            if not len(s):
                continue
            y = [float(s[f"cov{int(l * 100)}"].mean()) if f"cov{int(l * 100)}" in s else np.nan for l in LEVELS]
            ax[j].plot(LEVELS, y, "o-", ms=3, color=COL[r], label=LBL[r])
            pj["series"][LBL[r]] = [_r(x) for x in y]
        ax[j].set(xlabel="Nominal central-interval level", ylim=(0.0, 1.0), xlim=(0.45, 1.0))
        ax[j].set_title(f"({'ab'[j]}) {title}", fontsize=8)
        J["coverage"]["panels"].append(pj)
    ax[0].set_ylabel("Empirical coverage (cloudy pixels)")
    ax[1].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "uq_coverage_calibration.png"), dpi=300)
    plt.close(fig)


def fig_3d(case_dir, out):
    fd = os.path.join(case_dir or "", "figures")
    pa, pb = os.path.join(fd, "C7_vertical_profiles.png"), os.path.join(fd, "C6_xz_slice_yloc.png")
    if not case_dir or not (os.path.exists(pa) and os.path.exists(pb)):
        warn(f"3-D figure: {pa} / {pb} not found; skipped")
        return
    from PIL import Image
    a, b = Image.open(pa).convert("RGB"), Image.open(pb).convert("RGB")
    a2 = a.resize((b.size[0], int(a.size[1] * b.size[0] / a.size[0])))
    fig, ax = plt.subplots(2, 1, figsize=(5.6, 8.6), gridspec_kw={"height_ratios": [a2.size[1], b.size[1]]})
    for k, (im, l) in enumerate([(a2, "(a)"), (b, "(b)")]):
        ax[k].imshow(im)
        ax[k].axis("off")
        ax[k].text(0, 0, l, fontsize=10, va="bottom", weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "uq_3d_propagation.png"), dpi=250)
    plt.close(fig)


def fig_loco(release_dir, out, J):
    p = os.path.join(release_dir or "", "R3_3d_loco.csv")
    if not release_dir or not os.path.exists(p):
        warn(f"LOCO figure: {p} not found; skipped")
        return
    L = pd.read_csv(p)
    L = L[L.domain == "truth support"]
    if not len(L):
        warn("LOCO figure: no truth-support rows; skipped")
        return
    clouds = sorted(L.held_out_cloud.unique(), key=lambda k: (k != 54, k))      # reference cloud first
    x, w = np.arange(len(clouds)), 0.2
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
    J["loco"] = {"clouds": [str(int(k)) for k in clouds], "before": {}, "after": {}, "crps": {}}
    for i, (v, l) in enumerate(VAR3D):
        s = L[L.variant == v].set_index("held_out_cloud").reindex(clouds)
        if not s.cov80_after.notna().any():
            continue
        for k, (col, key) in enumerate([("cov80_gauss_before", "before"), ("cov80_after", "after"), ("CRPS_after", "crps")]):
            ax[k].bar(x + (i - 1.5) * w, s[col], w, color=VC[i], label=l)
            J["loco"][key][l] = [_r(q) for q in s[col]]
    for k, t in enumerate(["(a) 80% coverage, before 3-D recal.", "(b) 80% coverage, leave-one-cloud-out",
                           "(c) CRPS after recal. (1/km)"]):
        ax[k].set_xticks(x, [str(int(q)) for q in clouds])
        ax[k].set_xlabel("Cloud index")
        ax[k].set_title(t, fontsize=8)
        if k < 2:
            ax[k].axhline(0.8, ls="--", c="gray", lw=0.8)
            ax[k].set_ylim(0, 1)
    ax[0].set_ylabel("Coverage (truth-support voxels)")
    ax[2].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "uq_loco_3d_calibration.png"), dpi=300)
    plt.close(fig)


def fig_ood(release_dir, out, J):
    p = os.path.join(release_dir or "", "R4_ood_diagnosis_summary.csv")
    if not release_dir or not os.path.exists(p):
        warn(f"OOD figure: {p} not found; skipped")
        return
    S = pd.read_csv(p).set_index("dataset")
    order = [d for d in OOD_NAMES if d in S.index]
    if not order:
        warn("OOD figure: none of the expected datasets in the summary; skipped")
        return
    S = S.reindex(order)
    x = np.arange(len(order))
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
    ax[0].bar(x - 0.2, S.auroc_feature, 0.4, color="#31688e", label="Feature distance (Mahalanobis)")
    ax[0].bar(x + 0.2, S.auroc_epi, 0.4, color="#b5de2b", label="Ensemble spread (epistemic std)")
    ax[1].bar(x - 0.2, S.err_auroc_feature, 0.4, color="#31688e")
    ax[1].bar(x + 0.2, S.err_auroc_epi, 0.4, color="#b5de2b")
    for a_, yl, t in ((ax[0], "AUROC, shifted vs. reference pixels", "(a) Detecting the shifted scene"),
                      (ax[1], "AUROC, high-error pixels", "(b) Flagging high-error pixels")):
        a_.axhline(0.5, ls="--", c="gray", lw=0.8)
        a_.set_ylim(0.4, 1)
        a_.set_ylabel(yl)
        a_.set_title(t, fontsize=8)
        a_.set_xticks(x, [OOD_NAMES[d] for d in order])
    ax[0].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "uq_ood_detection.png"), dpi=300)
    plt.close(fig)
    J["ood"] = {"datasets": [OOD_NAMES[d].replace("\n", " ") for d in order],
                **{k: [_r(v) for v in S[k]] for k in ("auroc_feature", "auroc_epi", "err_auroc_feature", "err_auroc_epi")}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uq-root", default="output/uq_eval_40m_incloud_truemask", help="tree with the *_cal runs")
    p.add_argument("--raw-root", default="output/uq_eval_40m_truemask",
                   help="tree with the *_raw runs (same analysis mask as --uq-root)")
    p.add_argument("--compare-dir", default="output/compare_40m_incloud", help="C1_overall_long.csv (U-Net reference)")
    p.add_argument("--release-dir", default="output/release_40m_incloud")
    p.add_argument("--case-dir", default=None)
    p.add_argument("--out", default="output/manuscript_40m_incloud")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    T = {r: load_t1(a.uq_root, r) for r in ("single_cal", "multi_cal")}
    T.update({r: load_t1(a.raw_root, r) for r in ("single_raw", "multi_raw")})
    J = {"inputs": vars(a)}
    fig_per_angle(T, unet_ref(a.compare_dir), a.out, J)
    fig_coverage(T, a.out, J)
    fig_3d(a.case_dir, a.out)
    fig_loco(a.release_dir, a.out, J)
    fig_ood(a.release_dir, a.out, J)
    with open(os.path.join(a.out, "figdata.json"), "w") as f:
        json.dump(J, f, indent=1)
    print(f"[make_fig_manuscript_uq] -> {a.out}: " + ", ".join(sorted(x for x in os.listdir(a.out) if x.endswith(".png"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
