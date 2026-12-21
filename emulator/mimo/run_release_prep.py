#!/usr/bin/env python
"""Release preparation for the 40 m UQ product (steps 1-4 of the post-follow-up plan).

    python run_release_prep.py -y config/release_40m.yaml --stage all
    python run_release_prep.py -y config/release_40m.yaml --stage cases --group single --task 3   # one array task

Stages (in order; every stage warns and skips when its inputs are missing, finished outputs are kept
unless --force, and a failed stage writes <output_dir>/_FAILED.<stage>.txt and the next one runs):

  inputs            CPU  T1 input check again (run_followup_tests.py, fixed test_30h own-scene check)  [step 2]
  exclude           CPU  drop exclude_datasets (AOD0_WIND20) from the UQ / compare configs (.orig.yaml kept)  [4]
  clouds            CPU  pick held-out clouds of the 30 h scene and write their case-study configs   [step 3]
  ood_diagnosis     CPU  why OOD flagging is weak: shift harm, bootstrap CIs, reference-size curve, error-detection
  promote           CPU  install n705_clamp_cal as the deployed n705 eval config (make_n705_variants.py --promote)  [1]
  recal             GPU  recalibrate.py --skip-existing (the promoted variant keeps its calibration.json)
  uq_single         GPU  run_uq_analysis.py for single_raw / single_cal (parked n705 views are recomputed)
  uq_multi_analyze  CPU  run_uq_analysis.py --stage analyze for multi_raw / multi_cal (tables without excluded sets)
  merge_single      GPU  calibrated merged 30 h single-angle predictions for the case studies
  cases             CPU  case studies: task i < n_extra = held-out cloud i (truth + hull mask); task n_extra = the
                         original cloud (redone only if its inputs are newer, i.e. single after the promotion)
  compare           CPU  compare_uq_runs.py -y config/compare_40m.yaml
  calib3d           CPU  leave-one-cloud-out 3-D interval recalibration over the original + held-out clouds
  summary           CPU  <output_dir>/RELEASE_STATUS.md

The diversity-loss retraining demo runs separately (make_diversity_variants.py, slurm/submit_diversity.sh);
the summary stage includes its decision table when present.

Not possible without new data (reported in RELEASE_STATUS.md): regenerating AOD0_WIND20 and producing
AOD0_WIND10 (radiative-transfer runs), a second LES scene/time for a fully independent 3-D test (the
held-out clouds share the 30 h scene), Cox-Munk glint geometry (solar / camera azimuths).
"""
from __future__ import annotations

import argparse
import json
import filecmp
import glob
import os
import shutil
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
REC = os.path.join(REPO, "reconstruction")
sys.path.insert(0, HERE)
import run_followup_tests as F  # noqa: E402  (helpers: warn, ryaml, wyaml, run, done, auroc, bundles, 3-D fit)

warn, ryaml, wyaml, run, missing, done = F.warn, F.ryaml, F.wyaml, F.run, F.missing, F.done

CASE_LABELS = ["single_cal_truthmask", "single_cal_hullmask", "multi_cal_truthmask", "multi_cal_hullmask"]
DEFAULTS: Dict[str, Any] = {
    "output_dir": "output/release_40m",
    "followup_yaml": "config/followup_40m.yaml",
    "promote": {"base": "n705", "variant": "n705_clamp_cal",
                "deployed_config": "config/deployed_40m/config_n705_mimo_evaluate.yaml"},
    "exclude_datasets": ["AOD0_WIND20"],
    "uq_configs": {"single": ["config/uq_eval_40m_single_raw.yaml", "config/uq_eval_40m_single_cal.yaml"],
                   "multi": ["config/uq_eval_40m_multi_raw.yaml", "config/uq_eval_40m_multi_cal.yaml"]},
    "compare_yaml": "config/compare_40m.yaml",
    "recal_yaml": "config/recalibration_40m.yaml",
    "clouds": {"case_configs": {k: f"../../reconstruction/config/case_study_40m_{k}.yaml" for k in CASE_LABELS},
               "n_extra": 6, "area_ratio": [0.5, 2.0], "edge_margin_px": 48, "min_separation_px": 100,
               "n_samples": 32, "angle_attribution": False},
    "ood_diagnosis": {"reference": "baseline_10.5h", "layers": ["enc1", "bott", "d1"], "n_components": 32,
                      "n_boot": 200, "error_quantile": 0.9, "fit_fractions": [0.25, 0.5, 1.0],
                      "harmful_ratio": 1.2, "min_rows": 50, "seed": 0},
}
STAGES = ["inputs", "exclude", "clouds", "ood_diagnosis", "promote", "recal", "uq_single", "uq_multi_analyze",
          "merge_single", "cases", "compare", "calib3d", "summary"]
GPU_STAGES = {"recal", "uq_single", "merge_single"}


def out_path(C, *p) -> str:
    return os.path.join(C["output_dir"], *p)


# --------------------------------------------------------------------------- #
# step 2: input check (T1 with the own-scene fix)
# --------------------------------------------------------------------------- #
def stage_inputs(C, force):
    fy = C["followup_yaml"]
    run([sys.executable, "run_followup_tests.py", "-y", fy, "--stage", "inputs", "--force"])
    fc = F.load_config(fy)
    f = os.path.join(fc["output_dir"], "T1_inputs.csv")
    if os.path.exists(f):
        g = pd.read_csv(f)
        t = g[g.dataset == "test_30h"]
        os.makedirs(C["output_dir"], exist_ok=True)
        t.to_csv(out_path(C, "R2_test30h_inputs.csv"), index=False)
        bad = t[~t.flag.astype(str).str.startswith("ok")]
        print(f"[inputs] test_30h: {len(t)} views, {len(bad)} flagged" + (f":\n{bad.to_string(index=False)}" if len(bad) else ""))


# --------------------------------------------------------------------------- #
# step 4: drop broken datasets from the evaluation configs
# --------------------------------------------------------------------------- #
def _backup(p):
    bak = p.replace(".yaml", ".orig.yaml")
    if not os.path.exists(bak):
        shutil.copy2(p, bak)
        print(f"[exclude] original kept as {bak}")


def stage_exclude(C, force):
    drop = set(C.get("exclude_datasets") or [])
    if not drop:
        print("[exclude] nothing to exclude")
        return
    for p in C["uq_configs"]["single"] + C["uq_configs"]["multi"]:
        if missing(p):
            warn(f"exclude: {p} not found; skipped")
            continue
        u = ryaml(p)
        keep = [d for d in u.get("datasets", []) if d.get("name") not in drop]
        if len(keep) == len(u.get("datasets", [])):
            print(f"[exclude] {p}: already without {sorted(drop)}")
            continue
        _backup(p)
        u["datasets"] = keep
        wyaml(u, p, f"# {sorted(drop)} excluded by run_release_prep.py (original: {os.path.basename(p).replace('.yaml', '.orig.yaml')})")
    p = C["compare_yaml"]
    if not missing(p):
        c = ryaml(p)
        pd_ = c.get("plot_datasets") or []
        if any(d in drop for d in pd_):
            _backup(p)
            c["plot_datasets"] = [d for d in pd_ if d not in drop]
            wyaml(c, p, f"# {sorted(drop)} excluded by run_release_prep.py")


# --------------------------------------------------------------------------- #
# step 1: promote the clamped n705 and rerun what depends on it
# --------------------------------------------------------------------------- #
def stage_promote(C, force):
    P = C["promote"]
    vfile = os.path.join("config", f"{P['base']}_variants", "variants.yaml")
    if missing(vfile):
        warn(f"promote: {vfile} not found (run make_n705_variants.py --stage setup); skipped")
        return
    variants = ryaml(vfile).get("variants", {})
    tag = P["variant"]
    if tag not in variants:
        for suf in ("_cal", "_raw"):   # decision-table product names carry a UQ-kind suffix
            if tag.endswith(suf) and tag[: -len(suf)] in variants:
                warn(f"promote: {tag} is a product name; promoting variant {tag[: -len(suf)]}")
                tag = tag[: -len(suf)]
                break
    P = dict(P, variant=tag)
    src = variants.get(tag)
    if not src or missing(src):
        warn(f"promote: variant {P['variant']} has no config ({src}); skipped")
        return
    dst = P["deployed_config"]
    if not force and os.path.exists(dst) and filecmp.cmp(src, dst, shallow=False):
        print(f"[skip] {dst} already is {P['variant']} (use --force to promote again; that re-parks the UQ caches)")
        return
    run([sys.executable, "make_n705_variants.py", "--base", P["base"], "--promote", P["variant"]])


def stage_recal(C, force):
    run([sys.executable, "recalibrate.py", "-y", C["recal_yaml"]] + ([] if force else ["--skip-existing"]))


def _uq(paths, extra):
    for p in paths:
        if missing(p):
            warn(f"uq: {p} not found; skipped")
            continue
        run([sys.executable, "run_uq_analysis.py", "-y", p] + extra)


def stage_uq_single(C, force):
    _uq(C["uq_configs"]["single"], ["--overwrite"] if force else [])


def stage_uq_multi_analyze(C, force):
    _uq(C["uq_configs"]["multi"], ["--stage", "analyze"])


def stage_merge_single(C, force):
    # run_pipeline_40m.sh merge uses --skip-complete, which redoes a merged file older than any of its
    # configs / checkpoints / calibration files, so the promoted n705 config triggers the single merge.
    env = dict(os.environ, FORCE="1") if force else None
    print("[run] bash run_pipeline_40m.sh merge", flush=True)
    import subprocess
    if subprocess.run(["bash", os.path.join(REPO, "run_pipeline_40m.sh"), "merge"], cwd=REPO, env=env).returncode:
        warn("merge_single: run_pipeline_40m.sh merge returned non-zero (continuing)")


def stage_compare(C, force):
    if missing(C["compare_yaml"]):
        warn(f"compare: {C['compare_yaml']} not found; skipped")
        return
    run([sys.executable, "compare_uq_runs.py", "-y", C["compare_yaml"]])


# --------------------------------------------------------------------------- #
# step 3: held-out clouds of the 30 h scene
# --------------------------------------------------------------------------- #
def _case_cfgs(C) -> Dict[str, Dict]:
    out = {}
    for label, p in C["clouds"]["case_configs"].items():
        if missing(p):
            warn(f"clouds: {p} not found; {label} skipped")
            continue
        out[label] = ryaml(p)
    return out


def list_clouds(cfg: Dict) -> pd.DataFrame:
    """Filtered cloud list exactly as cloud_case_study_uq.select_cloud builds it (index = cloud_index)."""
    import xarray as xr
    from skimage import measure
    sys.path.insert(0, REC)
    from analyze_mystic_scene import filter_labels, generate_cloud_file_dataset
    t = float(cfg.get("time", 30.0))
    les_path = os.path.join(REC, cfg["data_path"], cfg["les_file"].format(time=t))
    if missing(les_path):
        raise FileNotFoundError(les_path)
    with xr.open_dataset(les_path) as les_:
        les = generate_cloud_file_dataset(les_.lwc.transpose("ny", "nx", "nz"), 10, les_.z, les_.dx, pad=0).load()
    dx = float(les.delx.data)
    binary = (les.lwc.sum(axis=2) > cfg["lwc_threshold"]).data
    _, props = filter_labels(binary, measure.regionprops(measure.label(binary)), cfg["min_diameter_km"] / dx)
    nx, ny = binary.shape
    rows = []
    for i, p in enumerate(props):
        sx, sy = p.slice
        rows.append({"cloud_index": i, "label": int(p.label), "area_px": int(p.area),
                     "diameter_km": float(p.equivalent_diameter * dx), "cx": float(p.centroid[0]),
                     "cy": float(p.centroid[1]), "edge_px": int(min(sx.start, sy.start, nx - sx.stop, ny - sy.stop))})
    return pd.DataFrame(rows)


def stage_clouds(C, force):
    P = C["clouds"]
    f = out_path(C, "R3_clouds.csv")
    if done(f, force):
        return
    cfgs = _case_cfgs(C)
    if not cfgs:
        warn("clouds: no case-study configs; skipped")
        return
    ref_cfg = next(iter(cfgs.values()))
    try:
        t = list_clouds(ref_cfg)
    except (OSError, ImportError, KeyError) as e:
        warn(f"clouds: cannot list clouds of the 30 h scene ({e!r}); held-out 3-D test skipped")
        return
    ref = int(ref_cfg.get("cloud_index", 54))
    if ref >= len(t):
        warn(f"clouds: reference cloud_index {ref} >= {len(t)} clouds; skipped")
        return
    a0 = t.loc[ref, "area_px"]
    lo, hi = P["area_ratio"]
    cand = t[(t.cloud_index != ref) & (t.area_px >= lo * a0) & (t.area_px <= hi * a0) & (t.edge_px >= P["edge_margin_px"])]
    cand = cand.assign(d=np.abs(np.log(cand.area_px / a0))).sort_values("d")
    chosen, pts = [], [(t.loc[ref, "cx"], t.loc[ref, "cy"])]
    for r in cand.itertuples():
        if all(np.hypot(r.cx - x, r.cy - y) >= P["min_separation_px"] for x, y in pts):
            chosen.append(int(r.cloud_index))
            pts.append((r.cx, r.cy))
        if len(chosen) >= int(P["n_extra"]):
            break
    if len(chosen) < int(P["n_extra"]):
        warn(f"clouds: only {len(chosen)} clouds meet area ratio {P['area_ratio']}, edge margin and separation "
             f"(asked for {P['n_extra']}); the extra array tasks will be no-ops")
    t["role"] = np.where(t.cloud_index == ref, "reference", np.where(t.cloud_index.isin(chosen), "held_out", ""))
    os.makedirs(C["output_dir"], exist_ok=True)
    t[t.role != ""].to_csv(f, index=False)
    t.to_csv(out_path(C, "R3_all_clouds.csv"), index=False)
    for label, cfg in cfgs.items():
        for ci in chosen:
            c = dict(cfg, cloud_index=ci, output_dir=cfg["output_dir"] + f"_cloud{ci:03d}")
            c["uq"] = dict(cfg.get("uq", {}), n_samples=int(P["n_samples"]))
            c["angle_attribution"] = dict(cfg.get("angle_attribution", {}), enabled=bool(P["angle_attribution"]))
            wyaml(c, _release_case_yaml(C, label, ci),
                  f"# held-out cloud {ci} for the 3-D recalibration test (run_release_prep.py)")
    print(t[t.role != ""].to_string(index=False))


def _release_case_yaml(C, label, ci) -> str:
    """Per-cloud case config; ``release_case_dir`` keeps parallel runs (e.g. the in-cloud fit) apart."""
    return os.path.join(REC, "config", C.get("release_case_dir") or "release", f"case_{label}_cloud{ci:03d}.yaml")


def _chosen(C) -> List[int]:
    f = out_path(C, "R3_clouds.csv")
    if missing(f):
        return []
    t = pd.read_csv(f)
    return [int(x) for x in t[t.role == "held_out"].cloud_index]


def stage_cases(C, force, group: Optional[str] = None, task: Optional[int] = None):
    groups = [group] if group else ["single", "multi"]
    chosen = _chosen(C)
    n = int(C["clouds"]["n_extra"])
    tasks = [task] if task is not None else list(range(n + 1))
    for g in groups:
        labels = [l for l in C["clouds"]["case_configs"] if l.startswith(g + "_")]
        for i in tasks:
            if i == n:                                     # the original case cloud
                for l in labels:
                    p = C["clouds"]["case_configs"][l]
                    if missing(p):
                        warn(f"cases: {p} not found; skipped")
                        continue
                    run([sys.executable, "cloud_case_study_uq.py", "-y", os.path.abspath(p)]
                        + ([] if force else ["--skip-done"]), cwd=REC)
                continue
            if i >= len(chosen):
                warn(f"cases: task {i} has no held-out cloud (stage clouds found {len(chosen)}); nothing to do")
                continue
            for l in labels:
                y = _release_case_yaml(C, l, chosen[i])
                if missing(y):
                    warn(f"cases: {y} not found (run stage clouds); skipped")
                    continue
                run([sys.executable, "cloud_case_study_uq.py", "-y", y] + ([] if force else ["--skip-done"]), cwd=REC)


def stage_calib3d(C, force):
    f = out_path(C, "R3_3d_loco.csv")
    if done(f, force):
        return
    cfgs = _case_cfgs(C)
    rows, params = [], []
    for label, cfg in cfgs.items():
        base = F._case_out(cfg)
        ncs = {int(cfg.get("cloud_index", 54)): sorted(glob.glob(os.path.join(base, "cloud_id*_uq_fields.nc")))}
        for ci in _chosen(C):
            ncs[ci] = sorted(glob.glob(os.path.join(base + f"_cloud{ci:03d}", "cloud_id*_uq_fields.nc")))
        have = {k: v[0] for k, v in ncs.items() if v}
        for k in sorted(set(ncs) - set(have)):
            warn(f"calib3d: {label} cloud {k} has no uq_fields.nc yet (stage cases); left out")
        if len(have) < 2:
            warn(f"calib3d: {label}: {len(have)} cloud(s) available, need >= 2 for leave-one-cloud-out; skipped")
            continue
        for k, nc in have.items():
            fits = [v for j, v in have.items() if j != k]
            try:
                r, p = F.calib3d_one(label, nc, fits, 4)
            except (KeyError, OSError, ValueError) as e:
                warn(f"calib3d: {label} held-out cloud {k}: {e!r}; skipped")
                continue
            for x in r:
                x["held_out_cloud"] = k
            p["held_out_cloud"] = k
            rows += r
            params.append(p)
    if not rows:
        warn("calib3d: nothing fitted")
        return
    os.makedirs(C["output_dir"], exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(f, index=False)
    pd.DataFrame(params).to_csv(out_path(C, "R3_3d_loco_params.csv"), index=False)
    cols = [c for c in ("cov80_ens_before", "cov80_gauss_before", "cov80_after", "CRPS_gauss_before", "CRPS_after") if c in t]
    s = t.groupby(["variant", "domain"])[cols].agg(["mean", "min", "max"]).round(3)
    s.columns = ["_".join(c) for c in s.columns]
    s.insert(0, "n_clouds", t.groupby(["variant", "domain"]).held_out_cloud.nunique())
    s.reset_index().to_csv(out_path(C, "R3_3d_loco_summary.csv"), index=False)
    print(s.to_string())


# --------------------------------------------------------------------------- #
# OOD diagnosis: data variability / data amount / model
# --------------------------------------------------------------------------- #
def _boot_auroc(neg, pos, gneg, gpos, n_boot, rng):
    """Block bootstrap (resampling tiles' block ids) of AUROC(neg < pos): 2.5 / 97.5 % bounds."""
    if not len(neg) or not len(pos):
        return np.nan, np.nan
    un, up = np.unique(gneg), np.unique(gpos)
    ineg = {g: np.flatnonzero(gneg == g) for g in un}
    ipos = {g: np.flatnonzero(gpos == g) for g in up}
    vals = []
    for _ in range(int(n_boot)):
        a = np.concatenate([ineg[g] for g in rng.choice(un, un.size)])
        b = np.concatenate([ipos[g] for g in rng.choice(up, up.size)])
        vals.append(F.auroc(neg[a], pos[b]))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def _calib_json(cfg_path, use_calibration_file=True):
    """calibration dict of a deployed model config (None, with a warning, if missing)."""
    if missing(cfg_path):
        return None
    mc = ryaml(cfg_path)
    p = (mc.get("calibration_file") if use_calibration_file else None) or os.path.join(mc["model_dir"], "calibration.json")
    if missing(p):
        warn(f"ood_diagnosis: calibration file {p} (from {cfg_path}) not found")
        return None
    with open(p) as fh:
        return json.load(fh)


def calib_ratios(old, new) -> Dict[str, Dict[str, float]]:
    """Per-view factors that turn bundle targets exported with ``old`` into ``new``:
    ale_std scales with t_scale and epi_std with t_spread (two-parameter transform, member mean unchanged)."""
    out = {}
    for ak, p_new in (new.get("angles") or {}).items():
        p_old = (old.get("angles") or {}).get(ak, {"t_scale": 1.0, "t_spread": 1.0})
        out[ak] = {"ale_std": float(p_new.get("t_scale", 1.0)) / max(float(p_old.get("t_scale", 1.0)), 1e-12),
                   "epi_std": float(p_new.get("t_spread", 1.0)) / max(float(p_old.get("t_spread", 1.0)), 1e-12)}
    return out


def rescale_bundle(B, ratios) -> Dict[str, np.ndarray]:
    """Copy of a bundle with target__{ale,epi}_std_v<ak> multiplied by the per-view ratios (abs_err unchanged)."""
    B = dict(B)
    for ak, r in ratios.items():
        for nm in ("ale_std", "epi_std"):
            k = f"target__{nm}_v{ak}"
            if k in B:
                B[k] = np.asarray(B[k], dtype=np.float64) * r[nm]
    return B


def _ood_rescalers(P, tags):
    """{bundle tag: ratios} from ood_diagnosis.rescale_calibration {from_configs, to_configs}; tags whose
    calibration files are missing are dropped (with a warning) so no mixed-calibration result is written."""
    rc = P.get("rescale_calibration")
    if not rc:
        return None
    out = {}
    for tag in tags:
        base = tag
        for suf in ("_cal", "_raw"):
            if base.endswith(suf):
                base = base[: -len(suf)]
        src = os.path.join(rc["from_configs"], f"config_{base}_mimo_evaluate.yaml")
        dst = os.path.join(rc["to_configs"], f"config_{base}_mimo_evaluate.yaml")
        old, new = _calib_json(src), _calib_json(dst)
        if old is None or new is None:
            warn(f"ood_diagnosis: cannot rescale {tag} ({src} -> {dst}); tag skipped")
            continue
        out[tag] = calib_ratios(old, new)
        print(f"[ood_diagnosis] {tag}: rescaled to {dst}: " + ", ".join(
            f"{ak} ale x{r['ale_std']:.2f} epi x{r['epi_std']:.2f}" for ak, r in sorted(out[tag].items())))
    return out


def stage_ood_diagnosis(C, force):
    P = C["ood_diagnosis"]
    f = out_path(C, "R4_ood_diagnosis.csv")
    if done(f, force):
        return
    fc = F.load_config(C["followup_yaml"])
    if missing(fc["reptax_yaml"]):
        warn(f"ood_diagnosis: {fc['reptax_yaml']} not found; skipped")
        return
    bdir = os.path.join(ryaml(fc["reptax_yaml"])["output_dir"], "bundles")
    tags = sorted(t for t in (os.listdir(bdir) if os.path.isdir(bdir) else []) if not t.endswith("_rand"))
    if not tags:
        warn(f"ood_diagnosis: no bundles in {bdir} (run the reptax export); skipped")
        return
    resc = _ood_rescalers(P, tags)
    if resc is not None:
        tags = [t for t in tags if t in resc]
    load = (lambda p, tg: rescale_bundle(F.load_bundle(p), resc[tg])) if resc is not None else (lambda p, tg: F.load_bundle(p))
    rng = np.random.default_rng(int(P["seed"]))
    rows = []
    for tag in tags:
        fref = os.path.join(bdir, tag, f"{P['reference']}.npz")
        if missing(fref):
            warn(f"ood_diagnosis: {fref} missing; {tag} skipped")
            continue
        B0 = load(fref, tag)
        g0 = np.asarray(B0["groups"]).astype(str)
        fit = F._half_split(g0)
        for layer in P["layers"]:
            k = f"view__{layer}"
            if k not in B0:
                continue
            X0 = B0[k].astype(np.float64)
            ok0 = np.isfinite(X0).all(1)
            hold = ok0 & ~fit
            fit_rows = np.flatnonzero(ok0 & fit)
            if fit_rows.size < P["min_rows"]:
                warn(f"ood_diagnosis: {tag}/{layer}: too few baseline rows; skipped")
                continue
            M = F.Mahalanobis(X0[fit_rows], int(P["n_components"]))
            s_id, u_id = M(X0[hold]), F._unc(B0, hold)
            subM = {}
            for fr in P["fit_fractions"]:
                if fr < 1:
                    sel = rng.choice(fit_rows, max(int(fr * fit_rows.size), int(P["min_rows"])), replace=False)
                    subM[fr] = F.Mahalanobis(X0[sel], int(P["n_components"]))
            for fo in sorted(glob.glob(os.path.join(bdir, tag, "*.npz"))):
                if fo == fref:
                    continue
                B = load(fo, tag)
                if k not in B:
                    continue
                X = B[k].astype(np.float64)
                ok = np.isfinite(X).all(1)
                if ok.sum() < P["min_rows"]:
                    continue
                g = np.asarray(B["groups"]).astype(str)[ok]
                s, u = M(X[ok]), F._unc(B, ok)
                tot_id, tot = np.hypot(u_id["epi_std"], u_id["ale_std"]), np.hypot(u["epi_std"], u["ale_std"])
                r = {"tag": tag, "layer": layer, "dataset": os.path.basename(fo)[:-4], "n_ood": int(ok.sum()),
                     "n_id": int(hold.sum()), "n_fit": int(fit_rows.size),
                     "n_blocks_ood": int(np.unique(g).size), "n_blocks_id": int(np.unique(g0[hold]).size),
                     "err_ratio": float(np.nanmedian(u["abs_err"]) / max(np.nanmedian(u_id["abs_err"]), 1e-12)),
                     "epi_ratio": float(np.nanmedian(u["epi_std"]) / max(np.nanmedian(u_id["epi_std"]), 1e-12)),
                     "epi_frac_id": float(np.nanmedian(u_id["epi_std"] ** 2 / np.maximum(tot_id ** 2, 1e-12)))}
                for name, a, b in (("feature", s_id, s), ("epi", u_id["epi_std"], u["epi_std"]), ("tot", tot_id, tot)):
                    r[f"auroc_{name}"] = F.auroc(a, b)
                    r[f"auroc_{name}_lo"], r[f"auroc_{name}_hi"] = _boot_auroc(a, b, g0[hold], g, P["n_boot"], rng)
                for fr, Ms in subM.items():
                    r[f"auroc_feature_fit{int(fr * 100)}"] = F.auroc(Ms(X0[hold]), Ms(X[ok]))
                r["auroc_feature_fit100"] = r["auroc_feature"]
                # does the score find the *harmful* pixels (large error), whichever dataset they are in?
                thr = np.nanquantile(u_id["abs_err"], float(P["error_quantile"]))
                err = np.concatenate([u_id["abs_err"], u["abs_err"]])
                bad = err > thr
                r["frac_high_err_ood"] = float(np.mean(u["abs_err"] > thr))
                for name, a, b in (("feature", s_id, s), ("epi", u_id["epi_std"], u["epi_std"]),
                                   ("ale", u_id["ale_std"], u["ale_std"]), ("tot", tot_id, tot)):
                    sc = np.concatenate([a, b])
                    r[f"err_auroc_{name}"] = F.auroc(sc[~bad], sc[bad]) if bad.any() and (~bad).any() else np.nan
                rows.append(r)
    if not rows:
        warn("ood_diagnosis: nothing computed")
        return
    t = pd.DataFrame(rows)
    os.makedirs(C["output_dir"], exist_ok=True)
    t.to_csv(f, index=False)
    hr = float(P["harmful_ratio"])

    def verdict(x):
        v = []
        if x.err_ratio < hr:
            v.append("mild shift (error <%.1fx ID)" % hr)
        if x.auroc_feature_hi - x.auroc_feature_lo > 0.1 or x.auroc_feature_fit100 - x.get("auroc_feature_fit50", x.auroc_feature_fit100) > 0.02:
            v.append("data-limited (wide CI or still improving with more reference data)")
        if x.auroc_feature_lo > x.auroc_epi_hi:
            v.append("model-limited (features see the shift, the ensemble spread does not)")
        if x.auroc_feature < 0.6:
            v.append("shift not visible in the representation")
        return "; ".join(v) or "detected"
    best = t.loc[t.groupby(["tag", "dataset"]).auroc_feature.idxmax()].copy()
    best["verdict"] = best.apply(verdict, axis=1)
    best.to_csv(out_path(C, "R4_ood_diagnosis_best_layer.csv"), index=False)
    agg = best.groupby("dataset").agg(
        n_models=("tag", "size"), err_ratio=("err_ratio", "median"), epi_ratio=("epi_ratio", "median"),
        epi_frac_id=("epi_frac_id", "median"), auroc_feature=("auroc_feature", "median"),
        auroc_epi=("auroc_epi", "median"), ci_width_feature=("auroc_feature_hi", "median"),
        err_auroc_tot=("err_auroc_tot", "median"), err_auroc_epi=("err_auroc_epi", "median"),
        err_auroc_feature=("err_auroc_feature", "median"))
    agg["ci_width_feature"] = (best.groupby("dataset").apply(lambda x: (x.auroc_feature_hi - x.auroc_feature_lo).median()))
    for key in ("mild shift", "data-limited", "model-limited", "not visible"):
        agg[f"n_{key.split()[0].replace('-', '_')}"] = best.groupby("dataset").verdict.apply(lambda v: int(v.str.contains(key).sum()))
    agg.round(3).reset_index().to_csv(out_path(C, "R4_ood_diagnosis_summary.csv"), index=False)
    print(agg.round(3).to_string())


# --------------------------------------------------------------------------- #
def _tbl(p, cols=None, n=40) -> str:
    if missing(p):
        return f"`{p}` not produced yet.\n"
    t = pd.read_csv(p)
    if cols:
        t = t[[c for c in cols if c in t]]
    return f"`{p}`\n\n```\n{t.head(n).round(3).to_string(index=False)}\n```\n"


def stage_summary(C, force):
    os.makedirs(C["output_dir"], exist_ok=True)
    cdir = ryaml(C["compare_yaml"]).get("output_dir", "output/compare_40m") if not missing(C["compare_yaml"]) else "output/compare_40m"
    fails = sorted(glob.glob(out_path(C, "_FAILED.*.txt")))
    L = ["# 40 m UQ product: release preparation\n",
         "Failed stages: " + (", ".join(os.path.basename(x)[8:-4] for x in fails) if fails else "none") + "\n",
         "## Step 1: promoted n705 (clamp + recalibration), product comparison\n",
         _tbl(os.path.join(cdir, "C2_summary.csv")),
         "## Step 2: test_30h inputs (own-scene check)\n",
         _tbl(out_path(C, "R2_test30h_inputs.csv"), ["vza", "nan_frac", "corr_rad_cot", "flag"]),
         "## Step 3: leave-one-cloud-out 3-D recalibration\n",
         _tbl(out_path(C, "R3_clouds.csv")), _tbl(out_path(C, "R3_3d_loco_summary.csv")),
         "## Step 4: excluded datasets\n", f"{C.get('exclude_datasets')}\n",
         "## OOD diagnosis (best layer per model)\n", _tbl(out_path(C, "R4_ood_diagnosis_summary.csv")),
         "## Diversity-loss retraining demo (make_diversity_variants.py)\n",
         _tbl(os.path.join(C.get("diversity_dir", "output/diversity_40m"), "D_decision.csv"),
              ["base", "variant", "RMSE", "CRPS", "epi_frac", "AUROC_epi_ood", "d_RMSE", "d_AUROC_epi_ood", "verdict"]),
         "## Not done (needs new data)\n",
         "- AOD0_WIND20 regeneration and AOD0_WIND10 (radiative-transfer runs).\n"
         "- A fully independent 3-D test on a second LES scene/time (held-out clouds share the 30 h scene).\n"
         "- Cox-Munk glint geometry (solar and per-camera view azimuths).\n"]
    with open(out_path(C, "RELEASE_STATUS.md"), "w") as f:
        f.write("\n".join(L))
    print(f"[summary] -> {out_path(C, 'RELEASE_STATUS.md')}")


FUN = {"inputs": stage_inputs, "exclude": stage_exclude, "clouds": stage_clouds, "ood_diagnosis": stage_ood_diagnosis,
       "promote": stage_promote, "recal": stage_recal, "uq_single": stage_uq_single,
       "uq_multi_analyze": stage_uq_multi_analyze, "merge_single": stage_merge_single, "cases": stage_cases,
       "compare": stage_compare, "calib3d": stage_calib3d, "summary": stage_summary}


def load_config(path):
    return F.deep_merge(DEFAULTS, ryaml(path) if path and os.path.exists(path) else {})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", default="config/release_40m.yaml")
    ap.add_argument("--stage", nargs="+", default=["all"], choices=STAGES + ["all", "cpu", "gpu"])
    ap.add_argument("--group", choices=["single", "multi"], default=None, help="cases: network group")
    ap.add_argument("--task", type=int, default=None, help="cases: array task (cloud slot; n_extra = original cloud)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    os.chdir(HERE)
    if a.yaml and not os.path.exists(a.yaml):
        warn(f"{a.yaml} not found; using defaults")
    C = load_config(a.yaml)
    st = (STAGES if "all" in a.stage else [s for s in STAGES if s not in GPU_STAGES] if "cpu" in a.stage
          else [s for s in STAGES if s in GPU_STAGES] if "gpu" in a.stage else [s for s in STAGES if s in a.stage])
    for s in st:
        print(f"\n===== {s} =====", flush=True)
        try:
            if s == "cases":
                stage_cases(C, a.force, a.group, a.task)
            else:
                FUN[s](C, a.force)
        except Exception as e:  # noqa: BLE001
            warn(f"stage {s} failed: {e!r} (continuing)")
            os.makedirs(C["output_dir"], exist_ok=True)
            with open(out_path(C, f"_FAILED.{s}{'' if a.task is None else f'.{a.group}{a.task}'}.txt"), "w") as f:
                f.write(repr(e) + "\n")


if __name__ == "__main__":
    main()
