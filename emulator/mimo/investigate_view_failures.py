"""Investigate single-angle view failures of the deployed 40 m MIMO product.

Default cases (config/investigate_40m.yaml):
  n60_AOD0_WIND05   -60 deg model on AOD0_WIND05 (RMSE ~99 vs 4.5-16 in other views)
  n705_test30h      -70.5 deg model (n705_clamp) on test_30h (RMSE ~70 vs multi-angle 24)

Stages (``--stage``; finished outputs are skipped unless --force):
  locate          CPU  from the UQ caches: where the error lives (heavy tail, clear-sky false
                       alarms vs cloudy misses, true-COT bins, member divergence, clamp hits,
                       truth beyond the training range, hotspots) vs the control dataset, the
                       neighbouring views and the multi-angle product at the same view
  inputs          CPU  radiance shift of the case view vs the control dataset (paired pixel
                       differences when both share the cloud field), all 9 views for context,
                       fraction outside the model's training input range, error vs radiance shift
  alt_models      GPU  top-k sweep trials of the same network (raw, uncalibrated) on the case
                       and control datasets: is the failure specific to the deployed checkpoint?
                       Also the pooled top-k ensemble
  counterfactual  GPU  deployed model on modified inputs of the case view (clear/cloudy swaps
                       with the control radiances, truth-free background offset, clip to the
                       training range, quantile matching to the control)
  summary         CPU  INVESTIGATE_STATUS.md with tables and rule-based verdicts
  cpu / gpu / all      groups

    python investigate_view_failures.py -y config/investigate_40m.yaml --stage cpu
    python investigate_view_failures.py -y config/investigate_40m.yaml --stage gpu --case 0
    python investigate_view_failures.py -y config/investigate_40m.yaml --stage summary

Missing caches, scene files, leaderboards or checkpoints are skipped with a warning.
Outputs: <output_dir>/<case>/{L_*.csv, I_*.csv, A_*.csv, X_*.csv, figures/} and
<output_dir>/INVESTIGATE_STATUS.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (_REPO, os.path.join(HERE, "pyct")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from emulator.mimo.pyct import uq_metrics as U  # noqa: E402

STAGES = ["locate", "inputs", "alt_models", "counterfactual", "summary"]
GPU_STAGES = {"alt_models", "counterfactual"}
COT_BINS = [0.0, 1.0, 5.0, 10.0, 20.0, 40.0, 80.0, np.inf]

DEFAULTS: Dict[str, Any] = {
    "output_dir": "output/investigate_40m",
    "uq_config": "config/uq_eval_40m_single_cal.yaml",
    "uq_dirs": {"single_raw": "output/uq_eval_40m/single_raw", "single_cal": "output/uq_eval_40m/single_cal",
                "multi_cal": "output/uq_eval_40m/multi_cal"},
    "leaderboard_dir": "output/deploy_40m",
    "cloud_threshold": 0.05,       # same footprint as the C1/C2 "cloudy" subset
    "mask_threshold": 1.0,         # truth COT defining cloudy pixels for swaps / regimes
    "mask_dilation": 3,            # px; keeps 3-D cloud-edge radiance with the cloud
    "max_pixels": 400_000,
    "top_k": 5,
    "device": "auto",
    "seed": 0,
    "cases": [],
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def warn(msg):
    print(f"[WARN] {msg}", flush=True)


def missing(p) -> bool:
    return not p or not os.path.exists(p)


def ryaml(p) -> Dict[str, Any]:
    with open(p) as f:
        return yaml.safe_load(f) or {}


def deep_merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    return deep_merge(DEFAULTS, ryaml(path) if path and os.path.exists(path) else {})


def case_dir(C, case):
    d = os.path.join(C["output_dir"], case["name"])
    os.makedirs(os.path.join(d, "figures"), exist_ok=True)
    return d


def done(path, force) -> bool:
    if not force and os.path.exists(path):
        print(f"[skip] {path} exists (use --force to redo)")
        return True
    return False


def cache_path(uq_dir, dataset, angle, noise=0.0):
    return os.path.join(uq_dir, "cache", f"{dataset}__vza{float(angle):+05.1f}__noise{noise:.3f}.npz")


def load_cache(path) -> Optional[Dict[str, Any]]:
    if missing(path):
        warn(f"cache {path} not found; skipped")
        return None
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["family"] = str(d.get("family", "laplace"))
    return d


def datasets_by_name(C) -> Dict[str, Dict[str, Any]]:
    if missing(C["uq_config"]):
        warn(f"{C['uq_config']} not found; dataset file paths unknown")
        return {}
    return {d["name"]: d for d in ryaml(C["uq_config"]).get("datasets", [])}


def model_cfg(path) -> Optional[Dict[str, Any]]:
    if missing(path):
        warn(f"model config {path} not found")
        return None
    from emulator.mimo.pyct.utils import read_yaml
    return read_yaml(path)


def train_ranges(mcfg) -> Dict[str, Any]:
    """Training ranges in physical units from the model's scalers (MinMax only; else None)."""
    out = {"in_lo": None, "in_hi": None, "out_lo": None, "out_hi": None, "loc_max": None}
    try:
        from emulator.mimo.pyct.utils import load_scalers
        isc, osc = load_scalers(mcfg)
    except Exception as e:  # noqa: BLE001
        warn(f"scalers not loadable ({e!r})")
        return out
    if isc is not None and hasattr(isc, "data_min_"):
        lo, hi = np.ravel(isc.data_min_).astype(float), np.ravel(isc.data_max_).astype(float)
        if mcfg.get("log_scale_input", False):
            lo, hi = np.exp(lo), np.exp(hi)
        out["in_lo"], out["in_hi"] = float(lo[0]), float(hi[0])
    if osc is not None and hasattr(osc, "data_max_"):
        out["out_lo"], out["out_hi"] = float(np.ravel(osc.data_min_)[0]), float(np.ravel(osc.data_max_)[0])
        oc = mcfg.get("output_clamp") or {}
        if oc:
            v = oc.get("loc_max", "auto")
            out["loc_max"] = (float(oc.get("loc_max_factor", 1.5)) * out["out_hi"]
                              if isinstance(v, str) and v.lower() == "auto" else (None if v is None else float(v)))
    return out


def _sub(n, max_px, rng):
    idx = np.arange(n)
    return idx if n <= max_px else rng.choice(idx, max_px, replace=False)


def summary_metrics(y, loc, scale, fam, max_px=400_000, seed=0) -> Dict[str, float]:
    """RMSE / bias / CRPS / cov80 / width80 on a flattened pixel set (members last)."""
    if y.size == 0:
        return {"N": 0}
    i = _sub(y.size, max_px, np.random.default_rng(seed))
    y, loc, scale = y[i], loc[i], scale[i]
    mean, ale, epi = U.member_moments(loc, scale, fam)
    err = mean - y
    pv = U.pit(y, loc, scale, fam)
    out = {"N": int(y.size), "RMSE": float(np.sqrt(np.mean(err ** 2))), "bias": float(err.mean()),
           "CRPS": float(np.mean(U.crps(y, loc, scale, fam))),
           "cov80": float(U.central_coverage(pv, 0.8).mean()),
           "std_tot_med": float(np.median(np.sqrt(ale + epi))),
           "epi_frac": float(epi.sum() / max((ale + epi).sum(), 1e-12))}
    try:
        out["width80"] = float(U.interval_width(loc, scale, fam, 0.8, max_n=50_000))
    except Exception:  # noqa: BLE001
        pass
    return out


# --------------------------------------------------------------------------- #
# stage: locate
# --------------------------------------------------------------------------- #
def error_anatomy(rec, thr, mthr, train, max_px, seed) -> Dict[str, Any]:
    y, loc, scale, fam = rec["tau_true"], rec["loc"], rec["scale"], rec["family"]
    mean, ale, epi = U.member_moments(loc, scale, fam)
    fp = np.isfinite(y) & ((y >= thr) | (mean >= thr))
    err = (mean - y)[fp]
    se = err ** 2
    sse = max(se.sum(), 1e-12)
    srt = np.sort(se)[::-1]
    out = summary_metrics(y[fp], loc[fp], scale[fp], fam, max_px, seed)
    for q in (0.001, 0.01, 0.05):
        k = max(int(np.ceil(q * se.size)), 1)
        out[f"sse_top{q * 100:g}pct"] = float(srt[:k].sum() / sse)
    k1 = max(int(np.ceil(0.01 * se.size)), 1)
    out["RMSE_wo_top1pct"] = float(np.sqrt(srt[k1:].mean())) if se.size > k1 else np.nan
    yy, mm = y[fp], mean[fp]
    fa = (yy < mthr) & (mm >= mthr)              # clear (truth COT < mask_threshold) predicted cloudy
    miss = (yy >= mthr) & (mm < mthr)
    out.update({"frac_false_alarm": float(fa.mean()), "sse_false_alarm": float(se[fa].sum() / sse),
                "frac_miss": float(miss.mean()), "sse_miss": float(se[miss].sum() / sse),
                "sse_cloudy": float(se[yy >= mthr].sum() / sse)})
    # members
    lm = loc[fp]                                 # [N, S]
    m_rmse = np.sqrt(np.mean((lm - yy[:, None]) ** 2, 0))
    out.update({"n_members": int(lm.shape[1]), "member_rmse_min": float(m_rmse.min()),
                "member_rmse_max": float(m_rmse.max()),
                "member_rmse_ratio": float(m_rmse.max() / max(np.median(m_rmse), 1e-12)),
                "worst_member": int(np.argmax(m_rmse))})
    # extremes / training range
    out["pred_max"] = float(np.nanmax(mm)) if mm.size else np.nan
    out["truth_max"] = float(np.nanmax(yy)) if yy.size else np.nan
    if train.get("out_hi") is not None:
        out["frac_truth_gt_train"] = float((yy > train["out_hi"]).mean())
        out["frac_pred_gt_train"] = float((mm > train["out_hi"]).mean())
        out["sse_truth_gt_train"] = float(se[yy > train["out_hi"]].sum() / sse)
    if train.get("loc_max") is not None:
        out["frac_member_at_clamp"] = float((lm >= 0.999 * train["loc_max"]).mean())
    out["scale_p99"] = float(np.percentile(scale[fp], 99)) if fp.any() else np.nan
    return out


def cot_bins(rec, thr) -> pd.DataFrame:
    y, fam = rec["tau_true"], rec["family"]
    mean, ale, epi = U.member_moments(rec["loc"], rec["scale"], fam)
    fp = np.isfinite(y) & ((y >= thr) | (mean >= thr))
    yy, err = y[fp], (mean - y)[fp]
    sse = max((err ** 2).sum(), 1e-12)
    rows = []
    for lo, hi in zip(COT_BINS[:-1], COT_BINS[1:]):
        b = (yy >= lo) & (yy < hi)
        if not b.any():
            continue
        rows.append({"cot_lo": lo, "cot_hi": hi, "N": int(b.sum()), "RMSE": float(np.sqrt(np.mean(err[b] ** 2))),
                     "bias": float(err[b].mean()), "sse_share": float((err[b] ** 2).sum() / sse),
                     "std_tot_med": float(np.median(np.sqrt((ale + epi)[fp][b])))})
    return pd.DataFrame(rows)


def hotspots(rec, thr, n=10) -> pd.DataFrame:
    """Connected regions of the top-1 % squared errors (pixel coordinates of the cached view)."""
    from scipy import ndimage
    y = rec["tau_true"]
    mean, _, _ = U.member_moments(rec["loc"], rec["scale"], rec["family"])
    err = mean - y
    fp = np.isfinite(y) & ((y >= thr) | (mean >= thr))
    if fp.sum() < 100:
        return pd.DataFrame()
    cut = np.percentile(err[fp] ** 2, 99)
    big = fp & (err ** 2 >= cut)
    lab, nl = ndimage.label(ndimage.binary_dilation(big, iterations=2))
    if not nl:
        return pd.DataFrame()
    se = np.where(big, err ** 2, 0.0)
    tot = max(se.sum(), 1e-12)
    ids = np.arange(1, nl + 1)
    share = ndimage.sum(se, lab, ids) / tot
    rows = []
    for k in np.argsort(share)[::-1][:n]:
        sl = ndimage.find_objects((lab == ids[k]).astype(int))[0]
        m = lab[sl] == ids[k]
        rows.append({"rank": len(rows) + 1, "x0": sl[0].start, "x1": sl[0].stop, "y0": sl[1].start, "y1": sl[1].stop,
                     "n_px": int(m.sum()), "sse_share_of_top1pct": float(share[k]),
                     "truth_mean": float(np.nanmean(y[sl][m])), "pred_mean": float(np.nanmean(mean[sl][m])),
                     "err_mean": float(np.nanmean(err[sl][m]))})
    out = pd.DataFrame(rows)
    out.attrs["n_regions"] = int(nl)
    return out


def fig_maps(recs: Dict[str, Dict[str, Any]], hs: pd.DataFrame, out_png, title):
    keys = [k for k, r in recs.items() if r is not None]
    if not keys:
        return
    win = None
    if len(hs):
        r0 = hs.iloc[0]
        cx, cy = int(r0.x0 + r0.x1) // 2, int(r0.y0 + r0.y1) // 2
        win = (slice(max(cx - 128, 0), cx + 128), slice(max(cy - 128, 0), cy + 128))
    fig, ax = plt.subplots(len(keys), 4, figsize=(9, 2.3 * len(keys)), squeeze=False)
    for i, k in enumerate(keys):
        r = recs[k]
        mean, ale, epi = U.member_moments(r["loc"], r["scale"], r["family"])
        y = r["tau_true"]
        panels = [("truth", y), ("mean", mean), ("error", mean - y), ("std", np.sqrt(ale + epi))]
        for j, (nm, a) in enumerate(panels):
            a = a[win] if win is not None and a.shape[0] > win[0].start else a
            vmax = np.nanpercentile(np.abs(a), 99.5) or 1.0
            im = ax[i, j].imshow(a.T, origin="lower", cmap="RdBu_r" if nm == "error" else "viridis",
                                 vmin=-vmax if nm == "error" else 0, vmax=vmax)
            ax[i, j].set_title(f"{k}: {nm}", fontsize=7)
            ax[i, j].axis("off")
            fig.colorbar(im, ax=ax[i, j], shrink=0.7)
    fig.suptitle(title + (" (zoom on the largest hotspot)" if win else ""), fontsize=8)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_err_vs_truth(recs, thr, out_png):
    keys = [k for k, r in recs.items() if r is not None]
    if not keys:
        return
    fig, ax = plt.subplots(1, len(keys), figsize=(3 * len(keys), 2.8), squeeze=False)
    for j, k in enumerate(keys):
        r = recs[k]
        mean, _, _ = U.member_moments(r["loc"], r["scale"], r["family"])
        y = r["tau_true"]
        fp = np.isfinite(y) & ((y >= thr) | (mean >= thr))
        ax[0, j].hexbin(y[fp], mean[fp], gridsize=60, bins="log", mincnt=1)
        hi = float(np.nanpercentile(np.r_[y[fp], mean[fp]], 99.9)) if fp.any() else 1.0
        ax[0, j].plot([0, hi], [0, hi], "k-", lw=0.6)
        ax[0, j].set(xlabel="true COT", ylabel="predicted mean", title=k)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def stage_locate(C, case, force):
    d = case_dir(C, case)
    f = os.path.join(d, "L_anatomy.csv")
    if done(f, force):
        return
    mc = model_cfg(case["model_config"])
    train = train_ranges(mc) if mc else {}
    thr, mthr = C["cloud_threshold"], C["mask_threshold"]
    a, ds, ctrl = float(case["vza"]), case["dataset"], case["control_dataset"]
    rows, bins, recs = [], [], {}
    items = [(p, ds, a, "case") for p in ("single_raw", "single_cal", "multi_cal")]
    items += [("single_cal", ctrl, a, "control")]
    items += [("single_cal", ds, float(v), "neighbour") for v in case.get("neighbour_vza", [])]
    for prod, dname, ang, role in items:
        u = C["uq_dirs"].get(prod)
        rec = load_cache(cache_path(u, dname, ang)) if u else None
        if rec is None:
            continue
        r = error_anatomy(rec, thr, mthr, train if prod.startswith("single") and ang == a else {},
                          C["max_pixels"], C["seed"])
        rows.append({"product": prod, "dataset": dname, "vza": ang, "role": role, **r})
        b = cot_bins(rec, thr)
        if len(b):
            bins.append(b.assign(product=prod, dataset=dname, vza=ang, role=role))
        if ang == a:
            recs[f"{prod}/{dname}"] = rec
    if not rows:
        warn(f"locate {case['name']}: no caches found; skipped")
        return
    pd.DataFrame(rows).to_csv(f, index=False)
    if bins:
        pd.concat(bins).to_csv(os.path.join(d, "L_cot_bins.csv"), index=False)
    key = f"single_cal/{ds}"
    hs = hotspots(recs[key], thr) if key in recs else pd.DataFrame()
    if len(hs):
        hs.to_csv(os.path.join(d, "L_hotspots.csv"), index=False)
    pair = {k: recs.get(k) for k in (f"single_cal/{ds}", f"single_cal/{ctrl}", f"multi_cal/{ds}")}
    fig_maps(pair, hs, os.path.join(d, "figures", "L_maps.png"), f"{case['name']} vza {a:+.1f}")
    fig_err_vs_truth(pair, thr, os.path.join(d, "figures", "L_pred_vs_truth.png"))
    # paired error change when case and control share the cloud field
    rc, r0 = recs.get(f"single_cal/{ds}"), recs.get(f"single_cal/{ctrl}")
    if rc is not None and r0 is not None and rc["tau_true"].shape == r0["tau_true"].shape \
            and np.allclose(rc["tau_true"], r0["tau_true"], equal_nan=True):
        mc_, _, _ = U.member_moments(rc["loc"], rc["scale"], rc["family"])
        m0, _, _ = U.member_moments(r0["loc"], r0["scale"], r0["family"])
        np.save(os.path.join(d, "L_paired_abs_err_change.npy"),
                (np.abs(mc_ - rc["tau_true"]) - np.abs(m0 - r0["tau_true"])).astype(np.float32))
    calib = os.path.join(mc.get("model_dir", ""), "calibration.json") if mc else ""
    if not missing(calib):
        with open(calib) as fh:
            p = json.load(fh).get("angles", {})
        with open(os.path.join(d, "L_calibration.json"), "w") as fh:
            json.dump(p, fh, indent=1)
    print(pd.DataFrame(rows)[["product", "dataset", "vza", "role", "RMSE", "CRPS", "sse_top1pct",
                              "sse_false_alarm", "member_rmse_ratio"]].round(3).to_string(index=False))


# --------------------------------------------------------------------------- #
# stage: inputs
# --------------------------------------------------------------------------- #
def read_view(fname, field, a) -> Optional[np.ndarray]:
    import xarray as xr
    from emulator.mimo.pyct.mimo_inference import vza_index
    if missing(fname):
        warn(f"{fname} not found")
        return None
    with xr.open_dataset(fname) as ds:
        da = ds[field].load()
    da = da.transpose("x", "y", "vza") if "vza" in da.dims else da
    if "vza" not in da.dims:
        return np.asarray(da.values)
    try:
        return np.asarray(da.values[..., vza_index(da, a)])
    except (KeyError, ValueError) as e:
        warn(f"{fname}: vza {a} not found ({e})")
        return None


def region_rows(arr, region):
    if region is None or arr is None:
        return arr
    ny = arr.shape[1]
    return arr[:, int(round(region[0] * ny)):int(round(region[1] * ny))]


def view_masks(tau, mthr, dil):
    from scipy import ndimage
    cloudy = np.isfinite(tau) & (tau >= mthr)
    if dil:
        cloudy = ndimage.binary_dilation(cloudy, iterations=int(dil))
    return cloudy, np.isfinite(tau) & ~cloudy


def stage_inputs(C, case, force):
    d = case_dir(C, case)
    f = os.path.join(d, "I_views.csv")
    if done(f, force):
        return
    D = datasets_by_name(C)
    ds, ctrl = D.get(case["dataset"]), D.get(case["control_dataset"])
    if ds is None or ctrl is None:
        warn(f"inputs {case['name']}: dataset or control not in {C['uq_config']}; skipped")
        return
    mc = model_cfg(case["model_config"]) or {}
    fin, ftg = mc.get("input_field", "rad"), mc.get("target_field", "tau")
    views = sorted(set([float(v) for v in case.get("context_vza", [])] + [float(case["vza"])]))
    paired = ds["target_fname"] == ctrl["target_fname"] and ds.get("region") == ctrl.get("region")
    rows = []
    for a in views:
        r1 = region_rows(read_view(ds["input_fname"], fin, a), ds.get("region"))
        r0 = region_rows(read_view(ctrl["input_fname"], fin, a), ctrl.get("region"))
        t1 = region_rows(read_view(ds["target_fname"], ftg, a), ds.get("region"))
        t0 = region_rows(read_view(ctrl["target_fname"], ftg, a), ctrl.get("region"))
        if any(v is None for v in (r1, r0, t1, t0)):
            continue
        c1, k1 = view_masks(t1, C["mask_threshold"], C["mask_dilation"])
        c0, k0 = view_masks(t0, C["mask_threshold"], C["mask_dilation"])
        row = {"vza": a, "paired": paired, "is_case_view": a == float(case["vza"])}
        for nm, r, cm, km in (("case", r1, c1, k1), ("ctrl", r0, c0, k0)):
            row.update({f"{nm}_clear_p50": float(np.nanmedian(r[km])) if km.any() else np.nan,
                        f"{nm}_clear_p95": float(np.nanpercentile(r[km], 95)) if km.any() else np.nan,
                        f"{nm}_cloudy_p50": float(np.nanmedian(r[cm])) if cm.any() else np.nan,
                        f"{nm}_p99": float(np.nanpercentile(r, 99))})
            tt = t1 if nm == "case" else t0
            ok = np.isfinite(r) & np.isfinite(tt)
            row[f"{nm}_spearman_rad_cot"] = float(pd.Series(r[ok][::17]).corr(pd.Series(tt[ok][::17]),
                                                                               method="spearman"))
        row["clear_p50_rel_change"] = row["case_clear_p50"] / row["ctrl_clear_p50"] - 1 \
            if row["ctrl_clear_p50"] else np.nan
        if paired and r1.shape == r0.shape:
            dr = r1 - r0
            row.update({"paired_dclear_mean": float(np.nanmean(dr[k1])), "paired_dclear_p99": float(np.nanpercentile(np.abs(dr[k1]), 99)),
                        "paired_dcloudy_mean": float(np.nanmean(dr[c1])),
                        "paired_rel_dclear": float(np.nanmean(dr[k1]) / max(np.nanmean(r0[k1]), 1e-12))})
        if a == float(case["vza"]):
            tr = train_ranges(mc) if mc else {}
            if tr.get("in_lo") is not None:
                row["case_frac_below_train"] = float((r1 < tr["in_lo"]).mean())
                row["case_frac_above_train"] = float((r1 > tr["in_hi"]).mean())
                row["ctrl_frac_above_train"] = float((r0 > tr["in_hi"]).mean())
            if tr.get("out_hi") is not None:
                row["case_frac_truth_above_train"] = float((t1 > tr["out_hi"]).mean())
            _fig_inputs(r1, r0, t1, paired, a, os.path.join(d, "figures", f"I_view{a:+05.1f}.png"), case)
            if paired:
                _err_vs_drad(C, case, r1 - r0, k1, d)
        rows.append(row)
    if not rows:
        warn(f"inputs {case['name']}: no views readable; skipped")
        return
    t = pd.DataFrame(rows)
    t.to_csv(f, index=False)
    print(t.round(4).to_string(index=False))


def _fig_inputs(r1, r0, t1, paired, a, out_png, case):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    lo, hi = np.nanpercentile(np.r_[r1.ravel()[::7], r0.ravel()[::7]], [0.1, 99.9])
    bins = np.linspace(lo, hi, 120)
    ax[0].hist(r0.ravel(), bins, histtype="step", density=True, label=case["control_dataset"])
    ax[0].hist(r1.ravel(), bins, histtype="step", density=True, label=case["dataset"])
    ax[0].set_yscale("log"); ax[0].legend(fontsize=6); ax[0].set(title=f"radiance vza {a:+.1f}")
    if paired and r1.shape == r0.shape:
        dr = r1 - r0
        v = np.nanpercentile(np.abs(dr), 99.5) or 1.0
        im = ax[1].imshow(dr.T, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
        ax[1].set_title("radiance change (case - control)"); fig.colorbar(im, ax=ax[1], shrink=0.8)
    else:
        im = ax[1].imshow(r1.T, origin="lower"); ax[1].set_title("case radiance"); fig.colorbar(im, ax=ax[1], shrink=0.8)
    im = ax[2].imshow(t1.T, origin="lower", vmax=np.nanpercentile(t1, 99.5)); ax[2].set_title("true COT")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    for x in ax[1:]:
        x.axis("off")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _err_vs_drad(C, case, dr, clear, d):
    rec = load_cache(cache_path(C["uq_dirs"]["single_cal"], case["dataset"], case["vza"]))
    if rec is None or rec["tau_true"].shape != dr.shape:
        if rec is not None:
            warn(f"inputs {case['name']}: cache grid {rec['tau_true'].shape} != radiance grid {dr.shape}; "
                 "error-vs-radiance-change table skipped")
        return
    mean, _, _ = U.member_moments(rec["loc"], rec["scale"], rec["family"])
    err = mean - rec["tau_true"]
    ok = np.isfinite(err) & np.isfinite(dr)
    q = np.nanpercentile(np.abs(dr[ok]), np.linspace(0, 100, 11))
    rows = []
    for lo, hi in zip(q[:-1], q[1:]):
        b = ok & (np.abs(dr) >= lo) & (np.abs(dr) <= hi)
        if b.any():
            rows.append({"abs_drad_lo": lo, "abs_drad_hi": hi, "N": int(b.sum()), "frac_clear": float(clear[b].mean()),
                         "RMSE": float(np.sqrt(np.mean(err[b] ** 2))), "bias": float(err[b].mean())})
    pd.DataFrame(rows).to_csv(os.path.join(d, "I_err_vs_drad.csv"), index=False)


# --------------------------------------------------------------------------- #
# GPU helpers
# --------------------------------------------------------------------------- #
def _device(C):
    import torch
    return ("cuda" if torch.cuda.is_available() else "cpu") if C["device"] == "auto" else C["device"]


def predict_view(mcfg, input_fname, target_fname, region, device):
    """Deployed inference path (tiling, stitching, clamp, calibration) -> view arrays."""
    from emulator.mimo.pyct.mimo_inference import load_model, predict_scene_views
    model = load_model(mcfg, device)
    try:
        out = predict_scene_views(model, mcfg, input_fname, target_fname, device=device, region=region)
    finally:
        del model
    return {"tau_true": out["tau_true"][..., 0], "loc": out["loc"][..., 0, :], "scale": out["scale"][..., 0, :],
            "family": out["family"]}


def _fp_metrics(rec, thr, max_px, seed):
    mean, _, _ = U.member_moments(rec["loc"], rec["scale"], rec["family"])
    y = rec["tau_true"]
    fp = np.isfinite(y) & ((y >= thr) | (mean >= thr))
    return summary_metrics(y[fp], rec["loc"][fp], rec["scale"][fp], rec["family"], max_px, seed)


def _save_rec(path, rec):
    np.savez_compressed(path, tau_true=rec["tau_true"].astype(np.float32), loc=rec["loc"].astype(np.float16),
                        scale=rec["scale"].astype(np.float16), family=rec["family"])


def _load_rec(path):
    with np.load(path, allow_pickle=False) as z:
        return {"tau_true": z["tau_true"], "loc": z["loc"].astype(np.float32),
                "scale": z["scale"].astype(np.float32), "family": str(z["family"])}


# --------------------------------------------------------------------------- #
# stage: alt_models
# --------------------------------------------------------------------------- #
def alt_candidates(C, case) -> List[Dict[str, Any]]:
    lb = os.path.join(C["leaderboard_dir"], f"leaderboard_{case['tag']}.csv")
    if missing(lb):
        warn(f"alt_models: {lb} not found; no sweep alternatives")
        return []
    t = pd.read_csv(lb)
    t = t[t.get("status", "finished") == "finished"] if "status" in t else t
    out = []
    for r in t.head(int(C["top_k"])).itertuples():
        ck, dd = getattr(r, "checkpoint", None), getattr(r, "data_dir", None)
        if missing(ck) or missing(dd):
            warn(f"alt_models: {r.run} checkpoint/data_dir missing ({ck}, {dd}); skipped")
            continue
        out.append({"run": r.run, "rank": len(out) + 1, "score": float(r.score), "checkpoint": ck, "data_dir": dd,
                    "val_rmse_cloudy_cot": float(getattr(r, "val_rmse_cloudy_cot", np.nan))})
    return out


def stage_alt_models(C, case, force):
    d = case_dir(C, case)
    f = os.path.join(d, "A_alternatives.csv")
    if done(f, force):
        return
    base = model_cfg(case["model_config"])
    D = datasets_by_name(C)
    if base is None or case["dataset"] not in D or case["control_dataset"] not in D:
        warn(f"alt_models {case['name']}: model config or datasets missing; skipped")
        return
    cands = alt_candidates(C, case)
    if not cands:
        return
    dev = _device(C)
    adir = os.path.join(d, "alt")
    os.makedirs(adir, exist_ok=True)
    rows, pooled = [], {}
    keep_clamp = bool(case.get("alt_keep_output_clamp", True))
    for c in cands:
        m = dict(base, model_checkpoint_paths=[c["checkpoint"]], model_dir=c["data_dir"].rstrip("/") + "/",
                 out_dir=c["data_dir"].rstrip("/") + "/", apply_calibration=False)
        if not keep_clamp:
            m.pop("output_clamp", None)
        row = {k: c[k] for k in ("run", "rank", "score", "val_rmse_cloudy_cot")}
        for role in ("dataset", "control_dataset"):
            dsn = case[role]
            ds = D[dsn]
            p = os.path.join(adir, f"{c['run']}__{dsn}.npz")
            try:
                rec = _load_rec(p) if os.path.exists(p) and not force else \
                    predict_view(m, ds["input_fname"], ds["target_fname"], ds.get("region"), dev)
            except (FileNotFoundError, OSError, RuntimeError, KeyError) as e:
                warn(f"alt_models {c['run']} / {dsn}: {e!r}; skipped")
                continue
            if not os.path.exists(p):
                _save_rec(p, rec)
            met = _fp_metrics(rec, C["cloud_threshold"], C["max_pixels"], C["seed"])
            row.update({f"{'case' if role == 'dataset' else 'ctrl'}_{k}": v for k, v in met.items()})
            pooled.setdefault(dsn, []).append(rec)
        if "case_RMSE" in row and "ctrl_RMSE" in row:
            row["rmse_ratio"] = row["case_RMSE"] / max(row["ctrl_RMSE"], 1e-12)
        rows.append(row)
        print(f"[alt] {c['run']}: case RMSE {row.get('case_RMSE', np.nan):.2f}  ctrl RMSE {row.get('ctrl_RMSE', np.nan):.2f}",
              flush=True)
    # pooled top-k ensemble (members concatenated)
    prow = {"run": f"pooled_top{len(cands)}", "rank": 0}
    for role in ("dataset", "control_dataset"):
        rs = pooled.get(case[role], [])
        if len(rs) >= 2 and all(r["tau_true"].shape == rs[0]["tau_true"].shape for r in rs):
            rec = {"tau_true": rs[0]["tau_true"], "loc": np.concatenate([r["loc"] for r in rs], -1),
                   "scale": np.concatenate([r["scale"] for r in rs], -1), "family": rs[0]["family"]}
            met = _fp_metrics(rec, C["cloud_threshold"], C["max_pixels"], C["seed"])
            prow.update({f"{'case' if role == 'dataset' else 'ctrl'}_{k}": v for k, v in met.items()})
    if "case_RMSE" in prow:
        prow["rmse_ratio"] = prow["case_RMSE"] / max(prow.get("ctrl_RMSE", np.nan), 1e-12)
        rows.append(prow)
    if rows:
        pd.DataFrame(rows).to_csv(f, index=False)


# --------------------------------------------------------------------------- #
# stage: counterfactual
# --------------------------------------------------------------------------- #
def _quantile_match(x, ref):
    ok = np.isfinite(x)
    qs = np.linspace(0, 100, 1001)
    src, dst = np.nanpercentile(x[ok], qs), np.nanpercentile(ref[np.isfinite(ref)], qs)
    out = x.copy()
    out[ok] = np.interp(x[ok], src, dst)
    return out


def perturb(kind, r1, r0, cloudy, train) -> Optional[np.ndarray]:
    """Modified radiance of the case view (full scene grid). r0 = control view (None if unpaired)."""
    if kind == "none":
        return r1
    if kind in ("swap_clear", "swap_cloudy"):
        if r0 is None or r0.shape != r1.shape:
            return None
        m = ~cloudy if kind == "swap_clear" else cloudy
        return np.where(m, r0, r1)
    if kind == "offset_p5":        # truth-free: shift so the darkest 5 % (background) match the control
        if r0 is None:
            return None
        return r1 - (np.nanpercentile(r1, 5) - np.nanpercentile(r0, 5))
    if kind == "clip_train":
        if train.get("in_lo") is None:
            return None
        return np.clip(r1, train["in_lo"], train["in_hi"])
    if kind == "quantile_match":
        return None if r0 is None else _quantile_match(r1, r0)
    raise ValueError(f"unknown perturbation {kind}")


def write_modified(input_fname, field, a, new_view, out_fname):
    import xarray as xr
    from emulator.mimo.pyct.mimo_inference import vza_index
    with xr.open_dataset(input_fname) as ds:
        ds = ds.load()
    da = ds[field].transpose("x", "y", "vza")
    vals = da.values.copy()
    vals[..., vza_index(da, a)] = new_view
    ds[field] = (("x", "y", "vza"), vals.astype(da.dtype))
    ds.to_netcdf(out_fname)


def stage_counterfactual(C, case, force):
    d = case_dir(C, case)
    f = os.path.join(d, "X_counterfactual.csv")
    if done(f, force):
        return
    mc = model_cfg(case["model_config"])
    D = datasets_by_name(C)
    ds, ctrl = D.get(case["dataset"]), D.get(case["control_dataset"])
    if mc is None or ds is None or ctrl is None:
        warn(f"counterfactual {case['name']}: model config or datasets missing; skipped")
        return
    mc = dict(mc, apply_calibration=bool(case.get("counterfactual_calibrated", True)))
    a = float(case["vza"])
    fin, ftg = mc.get("input_field", "rad"), mc.get("target_field", "tau")
    r1 = read_view(ds["input_fname"], fin, a)
    t1 = read_view(ds["target_fname"], ftg, a)
    if r1 is None or t1 is None:
        warn(f"counterfactual {case['name']}: case view unreadable; skipped")
        return
    paired = ds["target_fname"] == ctrl["target_fname"]
    r0 = read_view(ctrl["input_fname"], fin, a)
    if r0 is not None and (not paired or r0.shape != r1.shape):
        r0_pair = None
    else:
        r0_pair = r0
    cloudy, _ = view_masks(t1, C["mask_threshold"], C["mask_dilation"])
    train = train_ranges(mc)
    dev = _device(C)
    tmp = os.path.join(d, "tmp")
    os.makedirs(tmp, exist_ok=True)
    rows = []
    for kind in case.get("perturbations", ["none"]):
        ref = r0_pair if kind in ("swap_clear", "swap_cloudy") else r0
        new = perturb(kind, r1, ref, cloudy, train)
        if new is None:
            warn(f"counterfactual {case['name']}: {kind} not applicable (needs a paired control or MinMax scaler); skipped")
            continue
        out_nc = os.path.join(tmp, f"{kind}.nc")
        try:
            if kind == "none":
                rec = predict_view(mc, ds["input_fname"], ds["target_fname"], ds.get("region"), dev)
            else:
                write_modified(ds["input_fname"], fin, a, new, out_nc)
                rec = predict_view(mc, out_nc, ds["target_fname"], ds.get("region"), dev)
        except (FileNotFoundError, OSError, RuntimeError, KeyError, ValueError) as e:
            warn(f"counterfactual {case['name']} / {kind}: {e!r}; skipped")
            continue
        finally:
            if os.path.exists(out_nc) and not case.get("keep_modified_inputs", False):
                os.remove(out_nc)
        _save_rec(os.path.join(tmp, f"{kind}_pred.npz"), rec)
        met = _fp_metrics(rec, C["cloud_threshold"], C["max_pixels"], C["seed"])
        rows.append({"perturbation": kind, "frac_pixels_changed": float(np.mean(~np.isclose(new, r1, equal_nan=True))),
                     **met})
        print(f"[cf] {case['name']} {kind}: RMSE {met.get('RMSE', np.nan):.2f}", flush=True)
    if rows:
        t = pd.DataFrame(rows)
        r_none = t.loc[t.perturbation == "none", "RMSE"]
        if len(r_none):
            t["RMSE_change_vs_none"] = t["RMSE"] / float(r_none.iloc[0]) - 1
        t.to_csv(f, index=False)


# --------------------------------------------------------------------------- #
# stage: summary
# --------------------------------------------------------------------------- #
def _read(p):
    return pd.read_csv(p) if os.path.exists(p) else None


def verdicts(case, L, I, A, X) -> List[str]:
    v = []
    if L is not None and len(L):
        c = L[(L.role == "case") & (L["product"] == "single_cal")]
        k = L[L.role == "control"]
        if len(c):
            c = c.iloc[0]
            if len(k):
                v.append(f"Case RMSE {c.RMSE:.1f} vs control {k.iloc[0].RMSE:.1f} (same model, same view).")
            if c.get("sse_top1pct", 0) > 0.5:
                v.append(f"Heavy tail: the worst 1 % of pixels carry {c.sse_top1pct:.0%} of the squared error "
                         f"(RMSE without them {c.RMSE_wo_top1pct:.1f}); localized failure, see L_hotspots.csv.")
            else:
                v.append(f"Widespread error: worst 1 % of pixels carry only {c.sse_top1pct:.0%} of the squared error.")
            if c.get("sse_false_alarm", 0) > 0.3:
                v.append(f"Clear-sky false alarms carry {c.sse_false_alarm:.0%} of the squared error "
                         "(surface/aerosol signal read as cloud).")
            if c.get("member_rmse_ratio", 1) > 2:
                v.append(f"One member diverges (worst/median member RMSE {c.member_rmse_ratio:.1f}, member "
                         f"{int(c.worst_member)}).")
            if c.get("frac_truth_gt_train", 0) > 0.01:
                v.append(f"{c.frac_truth_gt_train:.1%} of footprint pixels have true COT above the training max "
                         f"({c.sse_truth_gt_train:.0%} of the squared error): target extrapolation.")
            if c.get("frac_member_at_clamp", 0) > 0.001:
                v.append(f"{c.frac_member_at_clamp:.2%} of member predictions sit at the output clamp.")
        m = L[(L.role == "case") & (L["product"] == "multi_cal")]
        if len(m) and len(c):
            v.append(f"Multi-angle product at the same view: RMSE {m.iloc[0].RMSE:.1f}.")
    if I is not None and len(I):
        cv = I[I.is_case_view]
        if len(cv):
            cv = cv.iloc[0]
            if "paired_rel_dclear" in I and np.isfinite(cv.get("paired_rel_dclear", np.nan)):
                rk = I.paired_rel_dclear.abs().rank(ascending=False)[cv.name]
                v.append(f"Paired clear-sky radiance change at this view {cv.paired_rel_dclear:+.1%} "
                         f"(rank {int(rk)} of {len(I)} views by magnitude).")
            for kk in ("case_frac_above_train", "case_frac_below_train"):
                if cv.get(kk, 0) > 0.001:
                    v.append(f"{cv[kk]:.2%} of case radiances are {'above' if 'above' in kk else 'below'} the "
                             "training input range.")
            if np.isfinite(cv.get("case_spearman_rad_cot", np.nan)):
                v.append(f"Radiance-COT Spearman at this view: case {cv.case_spearman_rad_cot:.2f}, control "
                         f"{cv.ctrl_spearman_rad_cot:.2f}.")
    if A is not None and len(A) and "rmse_ratio" in A:
        alts = A[A["rank"] > 0]
        bad = (alts.rmse_ratio > 2).sum()
        v.append(f"Sweep alternatives: {bad} of {len(alts)} top-{len(alts)} trials also fail (case/control RMSE "
                 f"ratio > 2); ratios {', '.join(f'{x:.1f}' for x in alts.rmse_ratio)}."
                 + (" Failure is tied to the view/data, not the selected checkpoint." if bad >= max(len(alts) - 1, 1)
                    else " Failure is checkpoint-specific: reselect with an OOD-aware criterion or deploy the "
                         "pooled ensemble."))
        p = A[A.run.str.startswith("pooled")]
        if len(p):
            v.append(f"Pooled top-k ensemble: case RMSE {p.iloc[0].case_RMSE:.1f}.")
    if X is not None and len(X) and "RMSE_change_vs_none" in X:
        for r in X[X.perturbation != "none"].itertuples():
            v.append(f"Counterfactual {r.perturbation}: RMSE {r.RMSE:.1f} ({r.RMSE_change_vs_none:+.0%}).")
    return v


def stage_summary(C, cases, force):
    L = ["# Single-angle view-failure investigation\n"]
    for case in cases:
        d = os.path.join(C["output_dir"], case["name"])
        Lt, It = _read(os.path.join(d, "L_anatomy.csv")), _read(os.path.join(d, "I_views.csv"))
        At, Xt = _read(os.path.join(d, "A_alternatives.csv")), _read(os.path.join(d, "X_counterfactual.csv"))
        L.append(f"## {case['name']}: {case['tag']} at vza {float(case['vza']):+.1f} on {case['dataset']} "
                 f"(control {case['control_dataset']})\n")
        for nm, t, cols in (("L_anatomy.csv", Lt, ["product", "dataset", "vza", "role", "RMSE", "CRPS", "cov80",
                                                   "sse_top1pct", "RMSE_wo_top1pct", "sse_false_alarm", "sse_miss",
                                                   "member_rmse_ratio", "frac_truth_gt_train", "pred_max"]),
                            ("I_views.csv", It, ["vza", "paired", "case_clear_p50", "ctrl_clear_p50",
                                                 "paired_rel_dclear", "case_spearman_rad_cot",
                                                 "ctrl_spearman_rad_cot", "case_frac_above_train"]),
                            ("A_alternatives.csv", At, ["run", "rank", "score", "case_RMSE", "ctrl_RMSE",
                                                        "rmse_ratio", "case_CRPS", "case_cov80"]),
                            ("X_counterfactual.csv", Xt, ["perturbation", "frac_pixels_changed", "RMSE", "CRPS",
                                                          "cov80", "RMSE_change_vs_none"])):
            if t is None:
                L.append(f"`{nm}`: not available (stage not run or skipped)\n")
                continue
            L.append(f"`{nm}`\n\n```\n{t[[c for c in cols if c in t]].round(3).to_string(index=False)}\n```\n")
        v = verdicts(case, Lt, It, At, Xt)
        L.append("Findings (rule-based, check against the figures):\n")
        L += [f"- {x}" for x in v] or ["- none yet"]
        L.append("")
    os.makedirs(C["output_dir"], exist_ok=True)
    p = os.path.join(C["output_dir"], "INVESTIGATE_STATUS.md")
    with open(p, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"[summary] -> {p}")


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", default="config/investigate_40m.yaml")
    ap.add_argument("--stage", nargs="+", default=["all"], choices=STAGES + ["all", "cpu", "gpu"])
    ap.add_argument("--case", default=None, help="case index or name (default: all cases)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    os.chdir(HERE)
    if not os.path.exists(a.yaml):
        warn(f"{a.yaml} not found; using defaults")
    C = load_config(a.yaml)
    cases = C["cases"]
    if a.case is not None:
        sel = [c for i, c in enumerate(cases) if str(i) == a.case or c["name"] == a.case]
        if not sel:
            warn(f"case {a.case} not in config ({len(cases)} cases); nothing to do")
            return 0
        cases = sel
    st = (STAGES if "all" in a.stage else [s for s in STAGES if s not in GPU_STAGES] if "cpu" in a.stage
          else [s for s in STAGES if s in GPU_STAGES] if "gpu" in a.stage else [s for s in STAGES if s in a.stage])
    fails = []
    for s in st:
        print(f"\n===== {s} =====", flush=True)
        if s == "summary":
            stage_summary(C, C["cases"], a.force)
            continue
        for case in cases:
            try:
                globals()[f"stage_{s}"](C, case, a.force)
            except Exception as e:  # noqa: BLE001 - keep the other cases/stages going
                import traceback
                traceback.print_exc()
                warn(f"{s} / {case['name']} failed: {e!r} (continuing)")
                fails.append(f"{s}.{case['name']}")
                os.makedirs(C["output_dir"], exist_ok=True)
                with open(os.path.join(C["output_dir"], f"_FAILED.{s}.{case['name']}.txt"), "w") as fh:
                    fh.write(repr(e))
    if fails:
        print(f"[done] failed: {', '.join(fails)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
