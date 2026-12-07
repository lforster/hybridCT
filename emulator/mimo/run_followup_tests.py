"""Follow-up tests for the 40 m MIMO UQ results (results check-in, December 2026).

    python run_followup_tests.py -y config/followup_40m.yaml --stage all
    python run_followup_tests.py -y config/followup_40m.yaml --stage inputs ood_score calib3d   # CPU only

Each test answers one open question from the compare stage. Every stage skips, with a
``[WARN]`` line, inputs that are missing, and stages that need data not in the repository say
so and do nothing (see "Not covered" below).

T1  inputs        Input / view-geometry check of every OOD radiance file against the 10.5 h
                  baseline, which shares its cloud field (AOD0_WIND20: off-nadir r ~ 0).
                  Per dataset x VZA: angle present, NaN fraction, radiance correlation with the
                  baseline at the same angle, after the best cyclic x-shift, and at the mirrored
                  angle (-VZA), and the radiance-COT correlation. Flags views whose geometry
                  looks shifted, mirrored or decorrelated.
                  Clear-sky check (n60 / AOD0_WIND05 sun glint): clear-pixel radiance by angle
                  relative to the baseline; joined with the per-angle RMSE from the compare run.
                  A Cox-Munk glint index is added only when ``inputs.glint_geometry`` gives the
                  solar and per-camera view azimuths (not stored in the radiance files).
T2  ood_score     Feature-distance OOD score from the Rep_Taxonomy bundles (no new inference):
                  PCA + shrinkage-covariance Mahalanobis distance in each network's layers,
                  fitted on half of the baseline blocks; AUROC (held-out baseline vs each OOD
                  dataset) and Spearman with |error|, next to the same scores for the epistemic
                  and aleatoric std.
T3  diversity_*   Member diversity vs OOD epistemic growth, using existing sweep trials:
                  per base network the best finished trial at each input-repetition
                  probability (and batch repetition), deployed and evaluated raw on the
                  baseline and OOD datasets; epistemic std ratio OOD / baseline per trial.
T4  bias_*        Location-corrected recalibration (multi-angle low bias): refit with
                  ``two_param_shift`` and ``two_param_gain`` (recalibrate.py) into separate
                  calibration files, evaluate, and compare against the current calibration.
T5  calib3d*      3-D interval recalibration from the case-study NetCDFs: Gaussian intervals
                  with variance a0 v_ens + a1 mu^2 + a2 (1 - p_in) m^2 + a3 m^2 (ensemble
                  spread, multiplicative tomography error, hull-miss term, floor) and a gain on
                  the mean, fitted by NLL on other clouds of the same scene (``calib3d_cases``
                  runs them) or, if none exist, on alternating y-blocks of the case cloud.
T6  registration_* Cross-angle CKA vs registration height: re-export single-angle networks
                  on the baseline at several ``cloud_height_avg`` values and compute linear CKA
                  for adjacent-angle and angle-vs-nadir pairs.

Not covered (needs data that is not in the repository):
  * Cox-Munk glint geometry without the solar / camera azimuths (set inputs.glint_geometry).
  * A member-diversity loss: needs a training-code change and new training runs, so T3 uses the
    diversity that the existing sweep already spans.
  * Per-pixel cloud-top-height registration: needs a 10.5 h cloud-top-height (LES) field; T6
    sweeps the single registration height instead.

Outputs: <output_dir>/T1_inputs.csv, T1_clear_sky.csv, T2_ood_scores.csv, diversity/T3_diversity.csv,
bias/compare/ + T4_bias.csv, T5_3d_recal.csv, T5_3d_params.csv, registration/T6_registration_cka.csv
(+ figures). Finished outputs are kept unless --force.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import subprocess
import sys
import zlib
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (_REPO, os.path.join(HERE, "pyct")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULTS: Dict[str, Any] = {
    "output_dir": "output/followup_40m",
    "uq_template": "config/uq_eval_40m_single_{kind}.yaml",
    "multi_uq_template": "config/uq_eval_40m_multi_{kind}.yaml",
    "recal_template": "config/recalibration_40m.yaml",
    "compare_template": "config/compare_40m.yaml",
    "deploy_yaml": "config/deploy_40m.yaml",
    "reptax_yaml": "config/reptax_40m.yaml",
    "compare_dir": "output/compare_40m",
    "inputs": {"reference": "baseline_10.5h", "datasets": None, "cot_threshold": 1.0, "clear_threshold": 0.05,
               "max_shift_px": 200, "min_corr_drop": 0.15, "clear_ratio_flag": 1.5, "glint_geometry": None},
    "ood_score": {"reference": "baseline_10.5h", "layers": ["enc1", "bott", "d1"], "n_components": 32,
                  "tags": None, "min_rows": 50},
    "diversity": {"bases": ["nadir", "n261", "261", "multiangle"], "by": ["p_mimo_input_repetition_probability"],
                  "datasets": ["baseline_10.5h", "SZA20", "SZA50", "AOD0_WIND05", "test_30h"],
                  "reference": "baseline_10.5h", "max_per_base": 4},
    "bias": {"methods": ["two_param_shift", "two_param_gain"], "groups": ["multi", "single"],
             "report_datasets": ["test_30h", "baseline_10.5h"]},
    "calib3d": {"case_configs": {
        "single_cal_truthmask": "../../reconstruction/config/case_study_40m_single_cal_truthmask.yaml",
        "single_cal_hullmask": "../../reconstruction/config/case_study_40m_single_cal_hullmask.yaml",
        "multi_cal_truthmask": "../../reconstruction/config/case_study_40m_multi_cal_truthmask.yaml",
        "multi_cal_hullmask": "../../reconstruction/config/case_study_40m_multi_cal_hullmask.yaml"},
        "extra_clouds": [], "n_blocks": 4, "case_n_samples": None},
    "registration": {"heights_km": [1.0, 1.55, 2.0, 2.5], "dataset": "baseline_10.5h",
                     "layers": ["enc1", "bott", "d1"], "tags": None, "reference_tag": "nadir"},
}
STAGES = ["inputs", "ood_score", "diversity_setup", "diversity_uq", "diversity_summary",
          "bias_recal", "bias_uq", "bias_compare", "calib3d_cases", "calib3d",
          "registration_export", "registration_cka"]
GPU_STAGES = {"diversity_setup", "diversity_uq", "bias_recal", "bias_uq", "registration_export"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def warn(msg: str) -> None:
    print(f"[WARN] {msg}", flush=True)


def ryaml(p: str) -> Dict[str, Any]:
    with open(p) as f:
        return yaml.safe_load(f) or {}


def wyaml(obj, p: str, header: str = "") -> str:
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w") as f:
        if header:
            f.write(header.rstrip() + "\n")
        yaml.safe_dump(obj, f, sort_keys=False, default_flow_style=None, width=120)
    print(f"[setup] wrote {p}")
    return p


def deep_merge(a: Dict, b: Dict) -> Dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def run(cmd: List[str], cwd: Optional[str] = None) -> int:
    print("[run] " + " ".join(cmd) + (f"   (in {cwd})" if cwd else ""), flush=True)
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode:
        warn(f"exit {r.returncode}: {' '.join(cmd)} (continuing)")
    return r.returncode


def missing(*paths) -> List[str]:
    return [p for p in paths if not p or not os.path.exists(p)]


def angle_key(a: float) -> str:
    return f"{float(a):+.1f}"


def done(path: str, force: bool) -> bool:
    if os.path.exists(path) and not force:
        print(f"[skip] {path} exists (use --force to redo)")
        return True
    return False


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok])[0])


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(score_pos > score_neg) (Mann-Whitney), ties counted half."""
    from scipy.stats import rankdata
    neg, pos = neg[np.isfinite(neg)], pos[np.isfinite(pos)]
    if not len(neg) or not len(pos):
        return np.nan
    r = rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def eval_cfg_path(dcfg: Dict, tag: str) -> str:
    return os.path.join(dcfg["eval_config_dir"], f"config_{tag}_mimo_evaluate.yaml")


def datasets_of(C: Dict) -> List[Dict[str, Any]]:
    p = C["uq_template"].format(kind="raw")
    if missing(p):
        warn(f"{p} not found; no dataset list")
        return []
    return ryaml(p).get("datasets", [])


# --------------------------------------------------------------------------- #
# T1 input / geometry and clear-sky checks
# --------------------------------------------------------------------------- #
def open_field(fname: str, field: str):
    import xarray as xr
    with xr.open_dataset(fname) as ds:
        if field not in ds:
            raise KeyError(f"{field} not in {fname} (variables: {list(ds.data_vars)})")
        da = ds[field].load()
    if "vza" in da.dims:
        da = da.transpose("x", "y", "vza")
    return da


def crop_region(a: np.ndarray, region) -> np.ndarray:
    if region is None:
        return a
    ny = a.shape[1]
    return a[:, int(round(region[0] * ny)):int(round(region[1] * ny))]


def view(da, a: float, tol: float = 0.5) -> Optional[np.ndarray]:
    if "vza" not in da.dims:
        return np.asarray(da.data, np.float64)
    v = np.asarray(da["vza"].values, float)
    i = int(np.argmin(np.abs(v - a)))
    return np.asarray(da.isel(vza=i).data, np.float64) if abs(v[i] - a) <= tol else None


def best_x_shift(r: np.ndarray, r0: np.ndarray, max_shift: int) -> int:
    """Cyclic x-shift s maximising corr(roll(r, -s), r0) (x is axis 0; FFT over x, summed over y)."""
    a = np.nan_to_num(r - np.nanmean(r))
    b = np.nan_to_num(r0 - np.nanmean(r0))
    cc = np.fft.irfft(np.fft.rfft(a, axis=0) * np.conj(np.fft.rfft(b, axis=0)), n=a.shape[0], axis=0).sum(1)
    lags = np.arange(a.shape[0])
    lags = np.where(lags > a.shape[0] // 2, lags - a.shape[0], lags)
    ok = np.abs(lags) <= max_shift
    return int(lags[ok][np.argmax(cc[ok])])


def cox_munk_index(sza, saa, vza, vaa, wind) -> float:
    """Relative sun-glint radiance (Cox & Munk 1954 isotropic slopes, no Fresnel term)."""
    ts, tv = np.deg2rad(sza), np.deg2rad(abs(vza))
    dphi = np.deg2rad(vaa - saa)
    cos2w = np.cos(ts) * np.cos(tv) + np.sin(ts) * np.sin(tv) * np.cos(dphi)   # s.v; dphi = 180: specular
    cosw = np.sqrt(max((1 + cos2w) / 2, 1e-12))
    cosb = np.clip((np.cos(ts) + np.cos(tv)) / (2 * cosw), 1e-6, 1)
    s2 = 0.003 + 0.00512 * float(wind)
    tanb2 = (1 - cosb ** 2) / cosb ** 2
    return float(np.exp(-tanb2 / s2) / (np.pi * s2 * 4 * np.cos(ts) * np.cos(tv) * cosb ** 4))


def _ds_param(fname: str, key: str) -> Optional[float]:
    m = re.search(key + r"([0-9]+(?:\.[0-9]+)?)", os.path.basename(fname))
    return float(m.group(1)) if m else None


def stage_inputs(C: Dict, force: bool) -> None:
    P = C["inputs"]
    out = C["output_dir"]
    f_geo, f_clear = os.path.join(out, "T1_inputs.csv"), os.path.join(out, "T1_clear_sky.csv")
    if done(f_geo, force):
        return
    dsets = datasets_of(C)
    by = {d["name"]: d for d in dsets}
    ref = by.get(P["reference"])
    if ref is None or missing(ref.get("input_fname"), ref.get("target_fname")):
        warn(f"inputs: reference {P['reference']} unavailable; T1 skipped")
        return
    fld_in, fld_t = P.get("input_field", "rad"), P.get("target_field", "tau")
    try:
        R0, T0 = open_field(ref["input_fname"], fld_in), open_field(ref["target_fname"], fld_t)
    except (OSError, KeyError) as e:
        warn(f"inputs: cannot read reference ({e}); T1 skipped")
        return
    angles = sorted(float(a) for a in np.asarray(R0["vza"].values, float))
    names = P.get("datasets") or [d["name"] for d in dsets]
    geo_rows, clear_rows = [], []
    ref_stats = {}
    for name in names:
        d = by.get(name)
        if d is None:
            warn(f"inputs: {name} is not in the dataset list; skipped")
            continue
        miss = missing(d.get("input_fname"), d.get("target_fname"))
        if miss:
            warn(f"inputs: {name} skipped, missing {miss}")
            geo_rows.append({"dataset": name, "vza": np.nan, "present": False, "flag": "file missing"})
            continue
        try:
            Rd = R0 if d is ref else open_field(d["input_fname"], fld_in)
            Td = T0 if d is ref else open_field(d["target_fname"], fld_t)
        except (OSError, KeyError) as e:
            warn(f"inputs: {name} unreadable ({e}); skipped")
            continue
        for a in angles:
            r, r0 = view(Rd, a), view(R0, a)
            t = view(Td, a)
            t0 = view(T0, a)
            if r is None:
                geo_rows.append({"dataset": name, "vza": a, "present": False, "flag": "angle missing"})
                continue
            r, r0 = crop_region(r, d.get("region")), crop_region(r0, ref.get("region"))
            t, t0 = crop_region(t, d.get("region")), crop_region(t0, ref.get("region"))
            if r.shape != r0.shape:
                # a different scene/domain (e.g. test_30h: full 30 h scene vs the 10.5 h y-half reference):
                # the pixelwise comparison with the reference is meaningless, so check the view against its
                # own COT only (shape, NaNs, radiance-COT rank correlation).
                if t is None or t.shape != r.shape:
                    geo_rows.append({"dataset": name, "vza": a, "present": True, "own_scene": True,
                                     "flag": f"radiance {r.shape} vs own COT {None if t is None else t.shape}"})
                    continue
                cl = t >= P["cot_threshold"]
                geo_rows.append({"dataset": name, "vza": a, "present": True, "own_scene": True,
                                 "nan_frac": float(np.mean(~np.isfinite(r))), "corr_same": np.nan,
                                 "best_shift_px": 0, "corr_shifted": np.nan, "corr_mirror": np.nan,
                                 "corr_rad_cot": spearman(r[cl], t[cl]), "cot_identical": True})
                continue
            cloudy = t0 >= P["cot_threshold"]
            clear = t0 < P["clear_threshold"]
            s = best_x_shift(r, r0, int(P["max_shift_px"]))
            rm = view(R0, -a)
            row = {"dataset": name, "vza": a, "present": True, "nan_frac": float(np.mean(~np.isfinite(r))),
                   "corr_same": pearson(r[cloudy], r0[cloudy]),
                   "best_shift_px": s, "corr_shifted": pearson(np.roll(r, -s, axis=0)[cloudy], r0[cloudy]),
                   "corr_mirror": pearson(r[cloudy], crop_region(rm, ref.get("region"))[cloudy]) if rm is not None else np.nan,
                   "corr_rad_cot": spearman(r[cloudy], t[cloudy]),
                   "cot_identical": bool(np.allclose(np.nan_to_num(t), np.nan_to_num(t0)))}
            if d is ref:
                ref_stats[a] = row["corr_rad_cot"]
            geo_rows.append(row)
            clear_rows.append({"dataset": name, "vza": a, "clear_frac": float(clear.mean()),
                               "clear_rad_mean": float(np.nanmean(r[clear])) if clear.any() else np.nan,
                               "cloudy_rad_mean": float(np.nanmean(r[cloudy])) if cloudy.any() else np.nan,
                               "sza": _ds_param(d["input_fname"], "SZA"), "wind": _ds_param(d["input_fname"], "WIND"),
                               "aod": _ds_param(d["input_fname"], "AOD")})
    g = pd.DataFrame(geo_rows)
    if g.empty:
        warn("inputs: nothing evaluated")
        return
    def flag(r):
        if not r.get("present", False) or isinstance(r.get("flag"), str):
            return r.get("flag") or "missing"
        f = []
        base = ref_stats.get(r["vza"], np.nan)
        if np.isfinite(base) and np.isfinite(r["corr_rad_cot"]) and abs(r["corr_rad_cot"]) < abs(base) - P["min_corr_drop"]:
            f.append("radiance-COT decorrelated")
        if r["best_shift_px"] != 0 and r["corr_shifted"] > r["corr_same"] + 0.1:
            f.append(f"shifted {int(r['best_shift_px']):+d} px")
        if np.isfinite(r["corr_mirror"]) and r["vza"] != 0 and r["corr_mirror"] > r["corr_same"] + 0.1:
            f.append("mirrored angle")
        if r["nan_frac"] > 0.01:
            f.append("NaNs")
        if not r.get("cot_identical", True):
            f.append("target differs from reference")
        own = r.get("own_scene") is True
        return "; ".join(f) or ("ok (own-scene check)" if own else "ok")
    def safe_flag(r):
        try:
            return flag(r)
        except Exception as e:  # one odd row must not lose the whole table
            return f"flag error: {e!r}"
    g["flag"] = g.apply(safe_flag, axis=1)
    os.makedirs(out, exist_ok=True)
    g.to_csv(f_geo, index=False)
    print(g[["dataset", "vza", "corr_same", "corr_rad_cot", "best_shift_px", "flag"]].round(3).to_string(index=False))

    c = pd.DataFrame(clear_rows)
    if not c.empty:
        refc = c[c.dataset == P["reference"]].set_index("vza")["clear_rad_mean"]
        c["clear_ratio_to_ref"] = c.clear_rad_mean / c.vza.map(refc)
        thr = float(P["clear_ratio_flag"])
        c["clear_flag"] = np.where((c.clear_ratio_to_ref > thr) | (c.clear_ratio_to_ref < 1 / thr), "clear-sky radiance shift", "ok")
        G = P.get("glint_geometry")
        if G:
            c["glint_index"] = [cox_munk_index(r.sza if r.sza is not None else G["sza"], G["saa"], r.vza,
                                               G["vaa"][angle_key(r.vza)], r.wind if r.wind is not None else 10.0)
                                if angle_key(r.vza) in G.get("vaa", {}) else np.nan for r in c.itertuples()]
        else:
            warn("inputs: no glint_geometry (solar azimuth + per-camera view azimuths); Cox-Munk index skipped, "
                 "clear-sky radiance check only")
        rm = os.path.join(C["compare_dir"], "C3_RMSE_wide.csv")
        if os.path.exists(rm):
            w = pd.read_csv(rm)
            col = next((k for k in ("single_cal", "single_raw") if k in w.columns), None)
            if col:
                base = w[w.dataset == P["reference"]].set_index("vza")[col]
                w["rmse_ratio_to_ref"] = w[col] / w.vza.map(base)
                c = c.merge(w[["dataset", "vza", "rmse_ratio_to_ref"]], on=["dataset", "vza"], how="left")
                rho = [{"dataset": n, "spearman_clear_vs_rmse": spearman(np.abs(np.log(x.clear_ratio_to_ref)), x.rmse_ratio_to_ref)}
                       for n, x in c.groupby("dataset") if n != P["reference"]]
                print(pd.DataFrame(rho).round(3).to_string(index=False))
        else:
            warn(f"inputs: {rm} not found; clear-sky check not joined with RMSE")
        c.to_csv(f_clear, index=False)
    _plot_t1(g, c, out)
    print(f"[inputs] -> {f_geo}, {f_clear}")


def _plot_t1(g, c, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), constrained_layout=True)
    for n, x in g[g.present == True].groupby("dataset"):  # noqa: E712
        x = x.sort_values("vza")
        ax[0].plot(x.vza, x.corr_rad_cot, "o-", ms=3, label=n)
    ax[0].set(xlabel="VZA [deg]", ylabel="Spearman(radiance, COT)", title="Cloudy pixels")
    if c is not None and not c.empty:
        for n, x in c.groupby("dataset"):
            x = x.sort_values("vza")
            ax[1].plot(x.vza, x.clear_ratio_to_ref, "o-", ms=3, label=n)
        ax[1].axhline(1, color="0.6", lw=0.7)
        ax[1].set(xlabel="VZA [deg]", ylabel="clear radiance / baseline", title="Clear pixels")
    ax[0].legend(fontsize=6, frameon=False)
    fig.savefig(os.path.join(out, "F_T1_inputs.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# T2 feature-distance OOD score
# --------------------------------------------------------------------------- #
def load_bundle(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class Mahalanobis:
    """PCA (on standardised features) + Ledoit-Wolf covariance; squared distance."""

    def __init__(self, X: np.ndarray, k: int):
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        Z = (X - self.mu) / self.sd
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        self.V = Vt[:min(k, Vt.shape[0])].T
        S = Z @ self.V
        try:
            from sklearn.covariance import LedoitWolf
            cov = LedoitWolf().fit(S).covariance_
        except ImportError:
            cov = np.cov(S, rowvar=False) + 1e-3 * np.eye(S.shape[1])
        self.P = np.linalg.pinv(np.atleast_2d(cov))
        self.m = S.mean(0)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        S = ((X - self.mu) / self.sd) @ self.V - self.m
        return np.einsum("ij,jk,ik->i", S, self.P, S)


def _half_split(groups: np.ndarray) -> np.ndarray:
    """True for rows of the fit half (stable hash of the block id)."""
    return np.array([zlib.crc32(str(g).encode()) % 2 == 0 for g in groups])


def stage_ood_score(C: Dict, force: bool) -> None:
    P = C["ood_score"]
    out = os.path.join(C["output_dir"], "T2_ood_scores.csv")
    if done(out, force):
        return
    if missing(C["reptax_yaml"]):
        warn(f"ood_score: {C['reptax_yaml']} not found; T2 skipped")
        return
    bdir = os.path.join(ryaml(C["reptax_yaml"])["output_dir"], "bundles")
    tags = P.get("tags") or (sorted(os.listdir(bdir)) if os.path.isdir(bdir) else [])
    if not tags:
        warn(f"ood_score: no bundles in {bdir} (run the reptax export first); T2 skipped")
        return
    rows = []
    for tag in tags:
        if tag.endswith("_rand"):
            continue
        fref = os.path.join(bdir, tag, f"{P['reference']}.npz")
        if missing(fref):
            warn(f"ood_score: {fref} missing; {tag} skipped")
            continue
        B0 = load_bundle(fref)
        fit = _half_split(B0["groups"])
        others = sorted(f for f in glob.glob(os.path.join(bdir, tag, "*.npz")) if f != fref)
        for layer in P["layers"]:
            k = f"view__{layer}"
            if k not in B0:
                warn(f"ood_score: {tag} has no {k}; skipped")
                continue
            X0 = B0[k].astype(np.float64)
            ok0 = np.isfinite(X0).all(1)
            if (ok0 & fit).sum() < P["min_rows"]:
                warn(f"ood_score: {tag}/{layer}: too few finite baseline rows; skipped")
                continue
            M = Mahalanobis(X0[ok0 & fit], int(P["n_components"]))
            hold = ok0 & ~fit
            s_id = M(X0[hold])
            unc_id = _unc(B0, hold)
            for f in others:
                B = load_bundle(f)
                if k not in B:
                    continue
                X = B[k].astype(np.float64)
                ok = np.isfinite(X).all(1)
                if ok.sum() < P["min_rows"]:
                    rows.append({"tag": tag, "layer": layer, "dataset": os.path.basename(f)[:-4], "n": int(ok.sum()),
                                 "error": "too few finite rows"})
                    continue
                s = M(X[ok])
                unc = _unc(B, ok)
                r = {"tag": tag, "layer": layer, "dataset": os.path.basename(f)[:-4], "n": int(ok.sum()),
                     "n_id": int(hold.sum()), "d2_ratio": float(np.median(s) / max(np.median(s_id), 1e-12)),
                     "auroc_feature": auroc(s_id, s), "rho_feature_abs_err": spearman(s, unc["abs_err"])}
                for u in ("epi_std", "ale_std"):
                    r[f"auroc_{u}"] = auroc(unc_id[u], unc[u])
                    r[f"rho_{u}_abs_err"] = spearman(unc[u], unc["abs_err"])
                rows.append(r)
    if not rows:
        warn("ood_score: no scores computed")
        return
    t = pd.DataFrame(rows)
    os.makedirs(C["output_dir"], exist_ok=True)
    t.to_csv(out, index=False)
    cols = [c for c in ("tag", "layer", "dataset", "auroc_feature", "auroc_epi_std", "auroc_ale_std", "d2_ratio") if c in t]
    print(t[cols].round(3).to_string(index=False))
    print(f"[ood_score] -> {out}")


def _unc(B: Dict[str, np.ndarray], sel: np.ndarray) -> Dict[str, np.ndarray]:
    """Row-wise uncertainty / error targets of a bundle, averaged over the predicted views."""
    out = {}
    for nm in ("epi_std", "ale_std", "abs_err"):
        ks = [k for k in B if k.startswith(f"target__{nm}_v")]
        out[nm] = np.nanmean(np.stack([B[k][sel] for k in ks], 1), 1) if ks else np.full(int(sel.sum()), np.nan)
    return out


# --------------------------------------------------------------------------- #
# T3 member diversity from existing sweep trials
# --------------------------------------------------------------------------- #
def _eligible(dcfg: Dict, base: str) -> Optional[pd.DataFrame]:
    lb_path = os.path.join(dcfg["output_dir"], f"leaderboard_{base}.csv")
    if missing(lb_path):
        warn(f"diversity: {lb_path} not found; {base} skipped")
        return None
    lb = pd.read_csv(lb_path)
    lb = lb[(lb.status == "finished") & lb.score.notna()]
    sel = dcfg.get("selection", {})
    lb = lb[lb.best_epoch.fillna(-1) >= sel.get("min_epochs", 0)]
    if sel.get("max_rmse_ratio") and lb.val_rmse_cloudy_cot.notna().any():
        lb = lb[lb.val_rmse_cloudy_cot <= sel["max_rmse_ratio"] * lb.val_rmse_cloudy_cot.min()]
    return lb.sort_values("score", ascending=sel.get("mode", "min") == "min").reset_index(drop=True)


def _div_dir(C):
    return os.path.join(C["output_dir"], "diversity")


def stage_diversity_setup(C: Dict, force: bool) -> None:
    from emulator.mimo.make_n705_variants import deploy_alt
    P = C["diversity"]
    if missing(C["deploy_yaml"]):
        warn(f"diversity: {C['deploy_yaml']} not found; skipped")
        return
    dcfg = ryaml(C["deploy_yaml"])
    plan = []
    for base in P["bases"]:
        lb = _eligible(dcfg, base)
        if lb is None or lb.empty:
            continue
        by = [b for b in P["by"] if b in lb.columns]
        if not by:
            warn(f"diversity: {base} leaderboard has none of {P['by']}; skipped")
            continue
        picks = lb.groupby(by, sort=True).head(1).head(int(P["max_per_base"]))
        for i, r in picks.iterrows():
            deployed = i == 0                           # rank 1 after the deploy filters = deployed network
            tag = base if deployed else f"{base}_div_{r.run.replace('trial_', 't')}"
            cfgp = eval_cfg_path(dcfg, tag)
            if not deployed and (force or missing(cfgp)):
                cfgp = deploy_alt(dcfg, base, r.run, tag, r.score)
            if not cfgp or missing(cfgp):
                warn(f"diversity: {base}/{r.run} could not be deployed; skipped")
                continue
            plan.append({"base": base, "tag": tag, "run": r.run, "deployed": deployed, "config": cfgp,
                         **{b: r[b] for b in by},
                         **{k: r.get(k) for k in ("p_mimo_batch_repetitions", "p_mimo_num_subnetworks",
                                                  "p_mimo_input_repetition_probability", "score",
                                                  "val_rmse_cloudy_cot") if k in r}})
    if not plan:
        warn("diversity: nothing to evaluate")
        return
    d = _div_dir(C)
    for p in plan:
        tmpl_p = (C["multi_uq_template"] if p["base"] == "multiangle" else C["uq_template"]).format(kind="raw")
        if missing(tmpl_p):
            warn(f"diversity: {tmpl_p} not found; {p['tag']} skipped")
            continue
        u = ryaml(tmpl_p)
        u["output_dir"] = os.path.join(d, "uq", p["tag"])
        u["models"] = [{"config": p["config"]}]
        u["datasets"] = [x for x in u.get("datasets", []) if x["name"] in P["datasets"]]
        u.pop("noise_dataset", None)
        u["noise_levels"] = [0.0]
        p["uq_yaml"] = wyaml(u, os.path.join(d, "config", f"uq_{p['tag']}.yaml"))
    pd.DataFrame(plan).to_csv(os.path.join(d, "diversity_plan.csv"), index=False)
    print(f"[diversity] plan -> {os.path.join(d, 'diversity_plan.csv')}")


def _plan(C) -> Optional[pd.DataFrame]:
    p = os.path.join(_div_dir(C), "diversity_plan.csv")
    if missing(p):
        warn(f"{p} not found; run --stage diversity_setup first")
        return None
    return pd.read_csv(p)


def stage_diversity_uq(C: Dict, force: bool) -> None:
    plan = _plan(C)
    if plan is None:
        return
    for r in plan.itertuples():
        if isinstance(getattr(r, "uq_yaml", None), str) and os.path.exists(r.uq_yaml):
            run([sys.executable, "run_uq_analysis.py", "-y", r.uq_yaml] + (["--overwrite"] if force else []))


def stage_diversity_summary(C: Dict, force: bool) -> None:
    plan = _plan(C)
    if plan is None:
        return
    P = C["diversity"]
    rows = []
    for r in plan.itertuples():
        f = os.path.join(_div_dir(C), "uq", r.tag, "tables", "T1_overall.csv")
        if missing(f):
            warn(f"diversity: {f} not found; {r.tag} skipped")
            continue
        t = pd.read_csv(f)
        t = t[t.subset == "cloudy"]
        g = t.groupby("dataset")[["RMSE", "CRPS", "cov80", "std_epi", "std_ale", "epi_frac"]].mean()
        if P["reference"] not in g.index:
            warn(f"diversity: {r.tag} has no {P['reference']} rows")
            continue
        for ds, x in g.iterrows():
            rows.append({**{k: getattr(r, k) for k in plan.columns if k not in ("config", "uq_yaml")},
                         "dataset": ds, **x.to_dict(),
                         "epi_ratio_to_ref": x.std_epi / max(g.loc[P["reference"], "std_epi"], 1e-12),
                         "epi_frac_ref": g.loc[P["reference"], "epi_frac"]})
    if not rows:
        warn("diversity: no evaluated trials")
        return
    t = pd.DataFrame(rows)
    out = os.path.join(_div_dir(C), "T3_diversity.csv")
    t.to_csv(out, index=False)
    cols = [c for c in ("base", "tag", "p_mimo_input_repetition_probability", "p_mimo_batch_repetitions", "dataset",
                        "RMSE", "epi_frac", "epi_ratio_to_ref") if c in t]
    print(t[cols].round(3).to_string(index=False))
    print(f"[diversity] -> {out}")


# --------------------------------------------------------------------------- #
# T4 location-corrected recalibration
# --------------------------------------------------------------------------- #
def _bias_dir(C):
    return os.path.join(C["output_dir"], "bias")


def _calfile(mcfg_path: str, method: str) -> str:
    m = ryaml(mcfg_path)
    base = m.get("calibration_file") or os.path.join(m["model_dir"], "calibration.json")
    return os.path.join(os.path.dirname(base), f"calibration_{method}.json")


def _bias_models(C, group):
    rc = ryaml(C["recal_template"])
    return [m for m in rc["models"] if m.get("group") == group and not missing(m["config"])]


def stage_bias_recal(C: Dict, force: bool) -> None:
    P = C["bias"]
    if missing(C["recal_template"]):
        warn(f"bias: {C['recal_template']} not found; skipped")
        return
    for method in P["methods"]:
        rc = ryaml(C["recal_template"])
        rc["method"] = method
        rc["output_dir"] = os.path.join(_bias_dir(C), f"recal_{method}")
        rc["models"] = []
        for g in P["groups"]:
            for m in _bias_models(C, g):
                rc["models"].append({**m, "overrides": {**m.get("overrides", {}),
                                                        "calibration_file": _calfile(m["config"], method)}})
        if not rc["models"]:
            warn("bias: no model configs found; skipped")
            return
        y = wyaml(rc, os.path.join(_bias_dir(C), "config", f"recal_{method}.yaml"))
        run([sys.executable, "recalibrate.py", "-y", y] + ([] if force else ["--skip-existing"]))


def stage_bias_uq(C: Dict, force: bool) -> None:
    P = C["bias"]
    if missing(C["recal_template"]):
        warn(f"bias: {C['recal_template']} not found; skipped")
        return
    for method in P["methods"]:
        for g in P["groups"]:
            tp = (C["multi_uq_template"] if g == "multi" else C["uq_template"]).format(kind="cal")
            if missing(tp):
                warn(f"bias: {tp} not found; {g} skipped")
                continue
            u = ryaml(tp)
            cal = {m["config"]: _calfile(m["config"], method) for m in _bias_models(C, g)}
            u["models"] = [dict(m, overrides={**m.get("overrides", {}), "calibration_file": cal[m["config"]]})
                           for m in u["models"] if m["config"] in cal and os.path.exists(cal[m["config"]])]
            if not u["models"]:
                warn(f"bias: no {method} calibration files for {g} (run bias_recal); skipped")
                continue
            u["output_dir"] = os.path.join(_bias_dir(C), "uq", f"{g}_{method}")
            u.pop("noise_dataset", None)
            u["noise_levels"] = [0.0]
            y = wyaml(u, os.path.join(_bias_dir(C), "config", f"uq_{g}_{method}.yaml"))
            run([sys.executable, "run_uq_analysis.py", "-y", y] + (["--overwrite"] if force else []))


def stage_bias_compare(C: Dict, force: bool) -> None:
    P = C["bias"]
    if missing(C["compare_template"]):
        warn(f"bias: {C['compare_template']} not found; skipped")
        return
    base = ryaml(C["compare_template"])
    runs = {}
    for g in P["groups"]:
        if f"{g}_cal" in base.get("runs", {}):
            runs[f"{g}_cal"] = base["runs"][f"{g}_cal"]
        for method in P["methods"]:
            d = os.path.join(_bias_dir(C), "uq", f"{g}_{method}")
            if os.path.exists(os.path.join(d, "tables", "T1_overall.csv")):
                runs[f"{g}_{method.replace('two_param_', '')}"] = d
            else:
                warn(f"bias: {d} has no results; not compared")
    if len(runs) < 2:
        warn("bias: fewer than two runs to compare; skipped")
        return
    cmp_ = dict(base, runs=runs, case_studies={}, output_dir=os.path.join(_bias_dir(C), "compare"),
                plot_datasets=P["report_datasets"])
    y = wyaml(cmp_, os.path.join(_bias_dir(C), "config", "compare.yaml"))
    run([sys.executable, "compare_uq_runs.py", "-y", y])
    f = os.path.join(cmp_["output_dir"], "C1_overall_long.csv")
    if os.path.exists(f):
        d = pd.read_csv(f)
        d = d[d.dataset.isin(P["report_datasets"])]
        keep = [c for c in ("variant", "dataset", "vza", "RMSE", "bias", "CRPS", "NLL", "cov80", "ECE") if c in d]
        d[keep].to_csv(os.path.join(_bias_dir(C), "T4_bias.csv"), index=False)
        print(d.pivot_table(index="variant", columns="dataset", values=["bias", "CRPS"]).round(3).to_string())


# --------------------------------------------------------------------------- #
# T5 3-D interval recalibration
# --------------------------------------------------------------------------- #
def _case_cfg(path):
    return ryaml(path) if os.path.exists(path) else None


def _case_out(cfg: Dict) -> str:
    t = float(cfg.get("time", 30.0))
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reconstruction",
                        cfg["output_dir"].format(time=t))


def stage_calib3d_cases(C: Dict, force: bool) -> None:
    P = C["calib3d"]
    if not P.get("extra_clouds"):
        warn("calib3d_cases: no calib3d.extra_clouds configured; the 3-D fit will use y-blocks of the case cloud")
        return
    rec = os.path.join(_REPO, "reconstruction")
    for label, path in P["case_configs"].items():
        cfg = _case_cfg(path)
        if cfg is None:
            warn(f"calib3d_cases: {path} not found; {label} skipped")
            continue
        for ci in P["extra_clouds"]:
            c = dict(cfg, cloud_index=int(ci), output_dir=cfg["output_dir"] + f"_cloud{int(ci):03d}")
            y = wyaml(c, os.path.join(rec, "config", "followup", f"case_{label}_cloud{int(ci):03d}.yaml"))
            cmd = [sys.executable, "cloud_case_study_uq.py", "-y", y, "--skip-done"]
            if P.get("case_n_samples"):
                cmd += ["--n-samples", str(P["case_n_samples"])]
            run(cmd, cwd=rec)


def _fields(nc: str) -> Dict[str, np.ndarray]:
    import xarray as xr
    with xr.open_dataset(nc) as ds:
        need = ["truth", "ens_mean", "ens_std", "p_in_mask"]
        miss = [k for k in need if k not in ds]
        if miss:
            raise KeyError(f"{nc} lacks {miss}")
        F = {k: np.asarray(ds[k].values, np.float64) for k in need}
        if "samples" in ds:
            F["samples"] = np.asarray(ds["samples"].values, np.float64)
    return F


def _design(F, m_ref):
    mu, v, o = F["ens_mean"], F["ens_std"] ** 2, 1.0 - np.clip(F["p_in_mask"], 0, 1)
    dom = (F["truth"] > 0) | (F["p_in_mask"] > 0) | (mu > 0)
    return mu[dom], v[dom], o[dom], F["truth"][dom], dom


def _var3d(theta, mu, v, o, m):
    e = np.exp(theta)
    return e[0] * v + e[1] * mu ** 2 + e[2] * o * m ** 2 + e[3] * m ** 2


def fit_3d(parts, m_ref):
    """Gaussian NLL fit of (log a0..a3, log gain) on voxels of the fit set."""
    from scipy.optimize import minimize
    mu = np.concatenate([p[0] for p in parts]); v = np.concatenate([p[1] for p in parts])
    o = np.concatenate([p[2] for p in parts]); y = np.concatenate([p[3] for p in parts])

    def nll(th):
        s2 = np.maximum(_var3d(th[:4], mu, v, o, m_ref), 1e-12)
        return float(np.mean(0.5 * np.log(2 * np.pi * s2) + 0.5 * (y - np.exp(th[4]) * mu) ** 2 / s2))
    best = None
    for x0 in ([0, -6, -6, -8, 0], [0, -3, -3, -6, 0], [1, -2, -1, -4, 0.1]):
        r = minimize(nll, np.array(x0, float), method="L-BFGS-B", bounds=[(-12, 6)] * 4 + [(-1.5, 1.5)])
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def gauss_scores(y, mean, sd) -> Dict[str, float]:
    from scipy.stats import norm
    z = (y - mean) / np.maximum(sd, 1e-12)
    out = {f"cov{int(a * 100)}": float(np.mean(np.abs(z) <= norm.ppf(0.5 + a / 2))) for a in (0.5, 0.8, 0.95)}
    out["CRPS"] = float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))
    out["NLL"] = float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * z ** 2))
    out["RMSE"] = float(np.sqrt(np.mean((mean - y) ** 2)))
    out["bias"] = float(np.mean(mean - y))
    return out


def ens_scores(y, S) -> Dict[str, float]:
    out = {}
    for a in (0.5, 0.8, 0.95):
        lo, hi = np.quantile(S, [(1 - a) / 2, (1 + a) / 2], axis=0)
        out[f"cov{int(a * 100)}"] = float(np.mean((y >= lo) & (y <= hi)))
    m = S.mean(0)
    out["RMSE"], out["bias"] = float(np.sqrt(np.mean((m - y) ** 2))), float(np.mean(m - y))
    return out


def calib3d_one(label: str, test_nc: str, fit_ncs: List[str], n_blocks: int):
    F = _fields(test_nc)
    mu_c = F["ens_mean"][F["p_in_mask"] > 0.5]
    m_ref = float(mu_c.mean()) if mu_c.size else float(np.nanmean(F["ens_mean"][F["ens_mean"] > 0]))
    if fit_ncs:
        scheme = f"other clouds ({len(fit_ncs)})"
        parts = [_design(_fields(f), m_ref)[:4] for f in fit_ncs]
        test_sel = np.ones(F["truth"].shape, bool)
    else:
        warn(f"calib3d {label}: no independent clouds; fitting on alternating y-blocks of the case cloud "
             "(optimistic; add calib3d.extra_clouds)")
        scheme = f"y-blocks ({n_blocks}) of the case cloud"
        ny = F["truth"].shape[1]
        blk = (np.arange(ny) * n_blocks // max(ny, 1)) % 2
        fit_sel = np.broadcast_to((blk == 0)[None, :, None], F["truth"].shape)
        test_sel = ~fit_sel
        Ff = {k: np.where(fit_sel, v, 0.0) if v.shape == F["truth"].shape else v for k, v in F.items() if k != "samples"}
        parts = [_design(Ff, m_ref)[:4]]
    th = fit_3d(parts, m_ref)
    mu, v, o, y, dom = _design(F, m_ref)
    keep = test_sel[dom]
    sd_after = np.sqrt(_var3d(th[:4], mu, v, o, m_ref))[keep]
    rows = []
    for domain, sub in (("union", np.ones(keep.sum(), bool)), ("truth support", (y[keep] > 0))):
        yt = y[keep][sub]
        before = gauss_scores(yt, mu[keep][sub], np.maximum(np.sqrt(v[keep][sub]), 1e-6))
        after = gauss_scores(yt, np.exp(th[4]) * mu[keep][sub], sd_after[sub])
        r = {"variant": label, "fit": scheme, "domain": domain, "N": int(sub.sum())}
        r.update({f"{k}_gauss_before": x for k, x in before.items()})
        r.update({f"{k}_after": x for k, x in after.items()})
        if "samples" in F:
            S = F["samples"][:, dom][:, keep][:, sub]
            r.update({f"{k}_ens_before": x for k, x in ens_scores(yt, S).items()})
        rows.append(r)
    params = {"variant": label, "fit": scheme, "a_ens": float(np.exp(th[0])), "a_mult": float(np.exp(th[1])),
              "a_hullmiss": float(np.exp(th[2])), "a_floor": float(np.exp(th[3])), "gain": float(np.exp(th[4])),
              "m_ref": m_ref}
    return rows, params


def stage_calib3d(C: Dict, force: bool) -> None:
    P = C["calib3d"]
    out = os.path.join(C["output_dir"], "T5_3d_recal.csv")
    if done(out, force):
        return
    rows, params = [], []
    for label, path in P["case_configs"].items():
        cfg = _case_cfg(path)
        if cfg is None:
            warn(f"calib3d: {path} not found; {label} skipped")
            continue
        d = _case_out(cfg)
        test = sorted(glob.glob(os.path.join(d, "cloud_id*_uq_fields.nc")))
        if not test:
            warn(f"calib3d: no cloud_id*_uq_fields.nc in {d}; {label} skipped")
            continue
        fits = []
        for ci in P.get("extra_clouds") or []:
            fits += sorted(glob.glob(os.path.join(d + f"_cloud{int(ci):03d}", "cloud_id*_uq_fields.nc")))
            if not fits:
                warn(f"calib3d: extra cloud {ci} for {label} not run yet (stage calib3d_cases)")
        try:
            r, p = calib3d_one(label, test[0], fits, int(P["n_blocks"]))
        except (KeyError, OSError, ValueError) as e:
            warn(f"calib3d: {label}: {e}; skipped")
            continue
        rows += r
        params.append(p)
    if not rows:
        warn("calib3d: nothing fitted")
        return
    os.makedirs(C["output_dir"], exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False)
    pd.DataFrame(params).to_csv(os.path.join(C["output_dir"], "T5_3d_params.csv"), index=False)
    cols = [c for c in ("variant", "domain", "cov80_ens_before", "cov80_gauss_before", "cov80_after",
                        "CRPS_gauss_before", "CRPS_after") if c in t]
    print(t[cols].round(3).to_string(index=False))
    print(f"[calib3d] -> {out}")


# --------------------------------------------------------------------------- #
# T6 registration height vs cross-angle CKA
# --------------------------------------------------------------------------- #
def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    den = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(hsic / den) if den > 0 else np.nan


def _reg_dir(C, h):
    return os.path.join(C["output_dir"], "registration", f"h{float(h):.2f}km")


def _single_models(C):
    rt = ryaml(C["reptax_yaml"])
    P = C["registration"]
    ms = []
    for m in rt.get("models", []):
        if missing(m["config"]):
            warn(f"registration: {m['config']} not found; {m['tag']} skipped")
            continue
        if ryaml(m["config"]).get("multiview"):
            continue
        if P.get("tags") and m["tag"] not in P["tags"]:
            continue
        ms.append(m)
    return rt, ms


FRAME_KEYS = ("input_field", "target_field", "dx", "resolution", "tile_size", "angles")


def _registration_frame(rt: Dict, singles: List[Dict]) -> Dict:
    """Registration frame for an export without the multi-angle network.

    export_representations.py takes missing frame keys (angles, tile size, fields) from the multi-angle
    config, or else from the first model, which for a single-angle network is one angle only. Fill them
    from the multi-angle config here; without one, use the union of the single networks' angles.
    """
    R = dict(rt.get("registration") or {})
    multi = None
    for m in rt.get("models", []):
        if not missing(m["config"]):
            mc = ryaml(m["config"])
            if mc.get("multiview"):
                multi = mc
                break
    if multi is None:
        warn("registration: no multi-angle config; frame taken from the single-angle configs")
        multi = dict(ryaml(singles[0]["config"]))
        multi["angles"] = sorted({float(a) for m in singles for a in (ryaml(m["config"]).get("angles") or [])})
    for k in FRAME_KEYS:
        if k not in R and k in multi:
            R[k] = multi[k]
    return R


def stage_registration_export(C: Dict, force: bool) -> None:
    P = C["registration"]
    if missing(C["reptax_yaml"]):
        warn(f"registration: {C['reptax_yaml']} not found; skipped")
        return
    rt, ms = _single_models(C)
    ds = [d for d in rt.get("datasets", []) if d["name"] == P["dataset"]]
    if not ms or not ds:
        warn("registration: no single-angle models or dataset; skipped")
        return
    frame = _registration_frame(rt, ms)
    for h in P["heights_km"]:
        c = copy.deepcopy(rt)
        c.update(output_dir=_reg_dir(C, h), models=ms, controls={}, datasets=ds, layers=list(P["layers"]),
                 member_layers=[], geo_id={"layers": []})
        c["registration"] = dict(frame, cloud_height_avg=float(h))
        y = wyaml(c, os.path.join(C["output_dir"], "registration", "config", f"reptax_h{float(h):.2f}.yaml"))
        run([sys.executable, "export_representations.py", "-y", y] + (["--overwrite"] if force else []))


def stage_registration_cka(C: Dict, force: bool) -> None:
    P = C["registration"]
    out = os.path.join(C["output_dir"], "registration", "T6_registration_cka.csv")
    if done(out, force):
        return
    if missing(C["reptax_yaml"]):
        warn(f"registration: {C['reptax_yaml']} not found; skipped")
        return
    _, ms = _single_models(C)
    vza = {m["tag"]: float(ryaml(m["config"])["angles"][0]) for m in ms}
    order = sorted(vza, key=vza.get)
    pairs = [(a, b) for a, b in zip(order[:-1], order[1:])]
    ref = P["reference_tag"]
    pairs += [(t, ref) for t in order if t != ref and (t, ref) not in pairs and (ref, t) not in pairs]
    rows = []
    for h in P["heights_km"]:
        bdir = os.path.join(_reg_dir(C, h), "bundles")
        B = {}
        for t in order:
            f = os.path.join(bdir, t, f"{P['dataset']}.npz")
            if os.path.exists(f):
                B[t] = load_bundle(f)
        if len(B) < 2:
            warn(f"registration: fewer than two bundles at h = {h} km ({bdir}); skipped")
            continue
        for a, b in pairs:
            if a not in B or b not in B:
                continue
            ka = pd.Index(B[a]["keys"].astype(str))
            kb = pd.Index(B[b]["keys"].astype(str))
            common = ka.intersection(kb)
            ia, ib = ka.get_indexer(common), kb.get_indexer(common)
            for layer in P["layers"]:
                k = f"view__{layer}"
                if k not in B[a] or k not in B[b]:
                    continue
                X, Y = B[a][k][ia].astype(float), B[b][k][ib].astype(float)
                ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
                rows.append({"height_km": float(h), "tag_a": a, "tag_b": b, "vza_a": vza[a], "vza_b": vza[b],
                             "layer": layer, "n_rows": int(ok.sum()),
                             "linear_cka": linear_cka(X[ok], Y[ok]) if ok.sum() > 10 else np.nan})
    if not rows:
        warn("registration: no CKA computed (run registration_export first)")
        return
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t.to_csv(out, index=False)
    t["pair"] = t.tag_a + "~" + t.tag_b
    print(t.pivot_table(index=["layer", "pair"], columns="height_km", values="linear_cka").round(3).to_string())
    print(f"[registration] -> {out}")


# --------------------------------------------------------------------------- #
FUN = {"inputs": stage_inputs, "ood_score": stage_ood_score, "diversity_setup": stage_diversity_setup,
       "diversity_uq": stage_diversity_uq, "diversity_summary": stage_diversity_summary,
       "bias_recal": stage_bias_recal, "bias_uq": stage_bias_uq, "bias_compare": stage_bias_compare,
       "calib3d_cases": stage_calib3d_cases, "calib3d": stage_calib3d,
       "registration_export": stage_registration_export, "registration_cka": stage_registration_cka}


def load_config(path: Optional[str]) -> Dict[str, Any]:
    return deep_merge(DEFAULTS, ryaml(path) if path and os.path.exists(path) else {})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", default="config/followup_40m.yaml")
    ap.add_argument("--stage", nargs="+", default=["all"], choices=STAGES + ["all", "cpu", "gpu"])
    ap.add_argument("--force", action="store_true", help="redo finished outputs")
    a = ap.parse_args(argv)
    os.chdir(HERE)
    if a.yaml and not os.path.exists(a.yaml):
        warn(f"{a.yaml} not found; using defaults")
    C = load_config(a.yaml)
    st = (STAGES if "all" in a.stage else [s for s in STAGES if s not in GPU_STAGES] if "cpu" in a.stage
          else [s for s in STAGES if s in GPU_STAGES] if "gpu" in a.stage else a.stage)
    for s in st:
        print(f"\n===== {s} =====", flush=True)
        try:
            FUN[s](C, a.force)
        except Exception as e:  # one failed test must not stop the others
            warn(f"stage {s} failed: {e!r} (continuing)")
            os.makedirs(C["output_dir"], exist_ok=True)
            with open(os.path.join(C["output_dir"], f"_FAILED.{s}.txt"), "w") as f:
                f.write(repr(e) + "\n")


if __name__ == "__main__":
    main()
