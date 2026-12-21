#!/usr/bin/env python
"""Error-uncertainty reliability binned by total, aleatoric and epistemic variance.

Reads the per-view prediction caches written by ``run_uq_analysis.py --stage predict``
(no new inference) and, for every (dataset, view angle):

  * bins cloudy pixels by quantiles of the predicted total, aleatoric and epistemic std
    and reports RMSE, root-mean-variance (RMV), bias, central-interval coverage
    (50/80/95 %) and ECE of the full predictive mixture in each bin;
  * bins jointly by aleatoric x epistemic std (aleatoric and epistemic are correlated,
    so the 1-D curves alone cannot separate them);
  * reports median aleatoric / epistemic std in bins of true COT, which tests the
    expectations "aleatoric grows toward high COT / saturation" and "epistemic grows in
    sparsely sampled COT regimes" (the second is relative to the reference scene's COT
    density, which is the closest available proxy for training density);
  * optionally saves example patches from low / middle / high bins for visual checks.

Stages (all resumable; existing outputs are skipped unless --overwrite):
  bins       one part file per (config, dataset, angle) in <output_dir>/binned_reliability/parts
  summarize  merge parts -> T7/T8/T9 tables, F11/F12/F13 figures, BINNED_STATUS.md

Missing caches, datasets or configs are skipped with a warning.

  python run_uq_binned_reliability.py -y config/uq_eval_40m_single_cal.yaml config/uq_eval_40m_multi_cal.yaml \
      --stage all --workers 8
  # SLURM array: one shard per task, then a summarize job (see slurm/submit_binned.sh)
  python run_uq_binned_reliability.py -y ... --stage bins --shard 3/16
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (_REPO, os.path.join(_REPO, "emulator", "mimo", "pyct")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from emulator.mimo.pyct import uq_metrics as U  # noqa: E402
from emulator.mimo.pyct.utils import read_yaml  # noqa: E402
from emulator.mimo.run_uq_analysis import (STYLE, WIDTH, SCALAR_KEYS, load_arrays,  # noqa: E402
                                           flatten_record, patch_ids, cloud_mask_mode)

COMPONENTS = (("tot", "Total"), ("ale", "Aleatoric"), ("epi", "Epistemic"))
LEVELS = np.round(np.linspace(0.05, 0.95, 19), 2)
SUBDIR = "binned_reliability"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _vza_label(a):
    return "nadir" if abs(a) < 1e-6 else f"{a:+.1f}°"


def _quantile_bins(x, n_bins):
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        return None, None
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    return edges, idx


def _bin_metrics(s, m, pv):
    err = s["mean"][m] - s["y"][m]
    _, cen, _ = U.calibration_curve(pv[m], LEVELS)
    out = {"N": int(m.sum()), "RMSE": float(np.sqrt(np.mean(err ** 2))), "bias": float(np.mean(err)),
           "RMV_tot": float(np.sqrt(np.mean(s["tot"][m]))),
           "RMV_ale": float(np.sqrt(np.mean(s["ale"][m]))),
           "RMV_epi": float(np.sqrt(np.mean(s["epi"][m]))),
           "ale_std_med": float(np.median(np.sqrt(s["ale"][m]))),
           "epi_std_med": float(np.median(np.sqrt(s["epi"][m]))),
           "epi_frac": float(s["epi"][m].sum() / max(s["tot"][m].sum(), 1e-12)),
           "y_med": float(np.median(s["y"][m])), "y_mean": float(np.mean(s["y"][m])),
           "ECE": U.ece(cen, LEVELS)}
    for lv in (0.5, 0.8, 0.95):
        out[f"cov{int(lv * 100)}"] = float(U.central_coverage(pv[m], lv).mean())
    return out


def _spearman(a, b):
    from scipy import stats
    if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(stats.spearmanr(a, b)[0])


# --------------------------------------------------------------------------- #
# task list
# --------------------------------------------------------------------------- #
def _config_tag(yaml_path, cfg):
    return os.path.basename(cfg["output_dir"].rstrip("/")) or os.path.splitext(os.path.basename(yaml_path))[0]


def _load_records_safe(cache_dir):
    """load_records, but an unreadable cache file is skipped with a warning."""
    recs = []
    for f in sorted(glob.glob(os.path.join(cache_dir, "*.npz"))):
        try:
            with np.load(f, allow_pickle=False) as z:
                r = {k: z[k].item() for k in SCALAR_KEYS if k in z.files}
        except Exception as e:
            print(f"[WARN] unreadable cache {f}: {e}; skipped (rerun run_uq_analysis.py --stage predict)")
            continue
        r["path"] = f
        recs.append(r)
    return recs


def build_tasks(yamls: List[str], datasets: List[str] | None) -> List[Dict[str, Any]]:
    tasks = []
    for y in yamls:
        if not os.path.exists(y):
            print(f"[WARN] skip config {y}: file not found")
            continue
        cfg = read_yaml(y)
        cfg.setdefault("cache_dir", os.path.join(cfg["output_dir"], "cache"))
        if not os.path.isdir(cfg["cache_dir"]):
            print(f"[WARN] skip config {y}: no cache dir {os.path.abspath(cfg['cache_dir'])} (run run_uq_analysis.py --stage predict)")
            continue
        cfg_ds = [d["name"] for d in cfg.get("datasets", [])]
        want = [d for d in (datasets or cfg_ds) if d in cfg_ds or not cfg_ds]
        for d in (datasets or []):
            if cfg_ds and d not in cfg_ds:
                print(f"[WARN] {os.path.basename(y)}: dataset {d} not in config; skipped")
        recs = [r for r in _load_records_safe(cfg["cache_dir"])
                if float(r.get("noise", 0.0)) == 0.0 and r.get("dataset") in want]
        found = {r["dataset"] for r in recs}
        for d in want:
            if d not in found:
                print(f"[WARN] {os.path.basename(y)}: no cached predictions for {d}; skipped")
        tag = _config_tag(y, cfg)
        for r in recs:
            tasks.append({"yaml": y, "tag": tag, "cfg": cfg, "rec": r})
    tasks.sort(key=lambda t: (t["tag"], t["rec"]["dataset"], float(t["rec"]["angle"])))
    return tasks


def _part_path(task):
    out = os.path.join(task["cfg"]["output_dir"], SUBDIR, "parts")
    r = task["rec"]
    return os.path.join(out, f"{r['dataset']}__vza{float(r['angle']):+05.1f}.json")


# --------------------------------------------------------------------------- #
# stage: bins
# --------------------------------------------------------------------------- #
def run_task(task, n_bins, n_joint, examples, overwrite, seed) -> Tuple[str, str]:
    fout = _part_path(task)
    if os.path.exists(fout) and not overwrite:
        return fout, "skip (exists)"
    cfg, rec = task["cfg"], task["rec"]
    A = cfg.get("analysis", {})
    thr, patch = A.get("cloud_threshold", 0.05), A.get("patch_size", 64)
    max_px = int(A.get("max_pixels", 400_000))
    min_px = int(A.get("min_cloudy_pixels", 100))
    try:
        full = load_arrays(rec)
        t = flatten_record(full, thr, patch, cloud_mask_mode(A))
    except Exception as e:  # unreadable cache
        return fout, f"skip (unreadable cache {os.path.basename(rec['path'])}: {e})"
    m = t["cloudy"]
    if m.sum() < min_px:
        return fout, f"skip ({int(m.sum())} cloudy pixels < {min_px})"
    idx = np.flatnonzero(m)
    rng = np.random.default_rng(seed)
    if idx.size > max_px:
        idx = np.sort(rng.choice(idx, max_px, replace=False))
    s = {k: v[idx] for k, v in t.items()}
    fam = rec["family"]
    pv = U.pit(s["y"], s["loc"], s["scale"], fam)
    err = s["mean"] - s["y"]
    base = {"config": task["tag"], "dataset": rec["dataset"], "group": rec.get("group", ""),
            "vza": float(rec["angle"]), "family": fam,
            "cloud_mask": "true_cot" if cloud_mask_mode(A) == "true" else "union"}   # 'true' would read back as a bool

    rows_1d = []
    rho = {}
    for comp, _ in COMPONENTS:
        sd = np.sqrt(s[comp])
        rho[comp] = _spearman(sd, np.abs(err))
        edges, b = _quantile_bins(sd, n_bins)
        if edges is None:
            continue
        for k in range(len(edges) - 1):
            mk = b == k
            if mk.sum() < 20:
                continue
            rows_1d.append({**base, "binned_by": comp, "bin": k, "std_lo": float(edges[k]),
                            "std_hi": float(edges[k + 1]), **_bin_metrics(s, mk, pv)})

    rows_2d = []
    ea, ba = _quantile_bins(np.sqrt(s["ale"]), n_joint)
    ee, be = _quantile_bins(np.sqrt(s["epi"]), n_joint)
    if ea is not None and ee is not None:
        for i in range(len(ea) - 1):
            for j in range(len(ee) - 1):
                mk = (ba == i) & (be == j)
                if mk.sum() < 20:
                    continue
                rows_2d.append({**base, "ale_bin": i, "epi_bin": j, **_bin_metrics(s, mk, pv)})

    rows_cot = []
    edges = np.unique(np.quantile(s["y"], np.linspace(0, 1, n_bins + 1)))
    if edges.size >= 2:
        b = np.clip(np.searchsorted(edges, s["y"], side="right") - 1, 0, len(edges) - 2)
        for k in range(len(edges) - 1):
            mk = b == k
            if mk.sum() < 20:
                continue
            rows_cot.append({**base, "cot_bin": k, "cot_lo": float(edges[k]), "cot_hi": float(edges[k + 1]),
                             "pixel_share": float(mk.mean()), **_bin_metrics(s, mk, pv)})

    summ = {**base, "N": int(s["y"].size), "spearman_tot": rho.get("tot"), "spearman_ale": rho.get("ale"),
            "spearman_epi": rho.get("epi"),
            "epi_frac": float(s["epi"].sum() / max(s["tot"].sum(), 1e-12)),
            "corr_ale_cot": _spearman(np.sqrt(s["ale"]), s["y"]),
            "corr_epi_cot": _spearman(np.sqrt(s["epi"]), s["y"]),
            "corr_ale_epi": _spearman(np.sqrt(s["ale"]), np.sqrt(s["epi"]))}
    for comp, _ in COMPONENTS:
        d = [r for r in rows_1d if r["binned_by"] == comp]
        if len(d) >= 3:
            summ[f"monotone_rmse_{comp}"] = _spearman(np.arange(len(d)), np.array([r["RMSE"] for r in d]))
            summ[f"cov80_min_{comp}"] = float(min(r["cov80"] for r in d))
            summ[f"cov80_max_{comp}"] = float(max(r["cov80"] for r in d))

    os.makedirs(os.path.dirname(fout), exist_ok=True)
    if examples:
        try:
            _save_examples(task, full, t, thr, patch, n_bins, examples)
        except Exception as e:  # figures are optional
            print(f"[WARN] examples skipped for {rec['dataset']} vza={float(rec['angle']):+.1f}: {e}")
    tmp = fout + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"summary": summ, "bins_1d": rows_1d, "bins_2d": rows_2d, "bins_cot": rows_cot}, f)
    os.replace(tmp, fout)
    return fout, "done"


def _save_examples(task, full, t, thr, patch, n_bins, n_ex):
    """Patches whose pixels fall mostly in the lowest / middle / highest bin of each component."""
    rec = full
    y = rec["tau_true"]
    if y.ndim != 2:
        return
    mean, ale, epi = U.member_moments(rec["loc"].reshape(-1, rec["loc"].shape[-1]).astype(np.float64),
                                      np.maximum(rec["scale"].reshape(-1, rec["scale"].shape[-1]), 1e-6)
                                      .astype(np.float64), rec["family"])
    mean, ale, epi = (a.reshape(y.shape) for a in (mean, ale, epi))
    pid = patch_ids(y.shape, patch)
    fdir = os.path.join(task["cfg"]["output_dir"], SUBDIR, "examples")
    os.makedirs(fdir, exist_ok=True)
    plt.rcParams.update(STYLE)
    for comp, title in (("ale", "Aleatoric"), ("epi", "Epistemic")):
        sd = np.sqrt(t[comp][t["cloudy"]])
        edges, b = _quantile_bins(sd, n_bins)
        if edges is None:
            continue
        pids = t["patch_id"][t["cloudy"]]
        picks = []
        for k, lab in ((0, "low"), (len(edges) // 2 - 1, "mid"), (len(edges) - 2, "high")):
            cnt = np.bincount(pids[b == k], minlength=pid.max() + 1)
            tot = np.maximum(np.bincount(pids, minlength=pid.max() + 1), 1)
            share = np.where(tot >= 50, cnt / tot, 0)
            for p in np.argsort(share)[::-1][:n_ex]:
                if share[p] > 0:
                    picks.append((lab, int(p), float(share[p])))
        if not picks:
            continue
        fig, axs = plt.subplots(len(picks), 5, figsize=(WIDTH, 1.35 * len(picks)), squeeze=False,
                                constrained_layout=True)
        for row, (lab, p, sh) in enumerate(picks):
            ii, jj = np.nonzero(pid == p)
            sl = (slice(ii.min(), ii.max() + 1), slice(jj.min(), jj.max() + 1))
            vmax = float(np.nanmax(y[sl])) or 1.0
            panels = ((y[sl], "truth", "viridis", 0, vmax), (mean[sl], "mean", "viridis", 0, vmax),
                      (np.abs(mean[sl] - y[sl]), "|error|", "magma", 0, None),
                      (np.sqrt(ale[sl]), "aleatoric std", "magma", 0, None),
                      (np.sqrt(epi[sl]), "epistemic std", "magma", 0, None))
            for c, (img, name, cmap, lo, hi) in enumerate(panels):
                im = axs[row, c].imshow(img, cmap=cmap, vmin=lo, vmax=hi)
                axs[row, c].set_xticks([]); axs[row, c].set_yticks([])
                if row == 0:
                    axs[row, c].set_title(name)
                fig.colorbar(im, ax=axs[row, c], shrink=0.8)
            axs[row, 0].set_ylabel(f"{lab} {comp}\npatch {p} ({sh:.0%})", fontsize=6)
        r = task["rec"]
        fig.suptitle(f"{title}-binned examples, {r['dataset']} {_vza_label(float(r['angle']))}")
        fig.savefig(os.path.join(fdir, f"EX_{comp}_{r['dataset']}__vza{float(r['angle']):+05.1f}.png"), dpi=150)
        plt.close(fig)


def stage_bins(tasks, args):
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        tasks = tasks[i::n]
        print(f"[bins] shard {i}/{n}: {len(tasks)} task(s)")
    todo = [t for t in tasks if args.overwrite or not os.path.exists(_part_path(t))]
    print(f"[bins] {len(tasks)} task(s), {len(tasks) - len(todo)} already done, {len(todo)} to run")
    focus = set(args.example_angles)
    jobs = [(t, args.n_bins, args.n_joint,
             args.examples if float(t["rec"]["angle"]) in focus and
             (not args.example_datasets or t["rec"]["dataset"] in args.example_datasets) else 0,
             args.overwrite, args.seed) for t in todo]
    n_fail = 0
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_task, *j): j[0] for j in jobs}
            for f in as_completed(futs):
                t = futs[f]
                try:
                    p, msg = f.result()
                except Exception as e:
                    n_fail += 1
                    p, msg = _part_path(t), f"FAILED: {e}"
                print(f"[bins] {t['tag']} {t['rec']['dataset']} vza={float(t['rec']['angle']):+.1f}: {msg}")
    else:
        for j in jobs:
            t = j[0]
            try:
                _, msg = run_task(*j)
            except Exception as e:
                n_fail += 1
                msg = f"FAILED: {e}"
            print(f"[bins] {t['tag']} {t['rec']['dataset']} vza={float(t['rec']['angle']):+.1f}: {msg}")
    if n_fail:
        print(f"[WARN] {n_fail} task(s) failed; rerun the same command to retry only those")


# --------------------------------------------------------------------------- #
# stage: summarize
# --------------------------------------------------------------------------- #
def _load_parts(cfg):
    pdir = os.path.join(cfg["output_dir"], SUBDIR, "parts")
    parts = []
    for f in sorted(glob.glob(os.path.join(pdir, "*.json"))):
        try:
            with open(f) as fh:
                parts.append(json.load(fh))
        except Exception as e:
            print(f"[WARN] unreadable part {f}: {e}; delete it and rerun --stage bins")
    return parts


def _write_empty_status(y, cfg):
    """No parts: write BINNED_STATUS.md with the likely cause so gather_results.py reports it."""
    out = os.path.join(cfg["output_dir"], SUBDIR)
    cache = cfg.get("cache_dir", os.path.join(cfg["output_dir"], "cache"))
    files = sorted(glob.glob(os.path.join(cache, "*.npz"))) if os.path.isdir(cache) else []
    n0 = sum(1 for f in files if "__noise0.000" in os.path.basename(f))
    if not os.path.isdir(cache):
        why = (f"cache dir {os.path.abspath(cache)} does not exist; run run_uq_analysis.py -y {y} "
               "--stage predict (or set cache_dir in the config if the caches live elsewhere)")
    elif not files:
        why = f"cache dir {os.path.abspath(cache)} has no .npz files; rerun run_uq_analysis.py --stage predict"
    elif not n0:
        why = f"{len(files)} cache file(s) in {os.path.abspath(cache)} but none at noise 0"
    else:
        why = (f"{n0} noise-0 cache file(s) found but no parts: the bins stage did not run or every task "
               "failed; check the [bins] lines in the SLURM logs, then rerun --stage bins")
    print(f"[WARN] {os.path.basename(y)}: no parts; {why}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "BINNED_STATUS.md"), "w") as f:
        f.write(f"# Binned reliability: {os.path.basename(y)}\n\nNO RESULTS. {why}\n\n"
                f"- config: {os.path.abspath(y)}\n- output_dir: {os.path.abspath(cfg['output_dir'])}\n"
                f"- cache files: {len(files)} (noise 0: {n0})\n")


def summarize(yamls, args):
    plt.rcParams.update(STYLE)
    for y in yamls:
        if not os.path.exists(y):
            print(f"[WARN] skip config {y}: file not found")
            continue
        cfg = read_yaml(y)
        parts = _load_parts(cfg)
        if not parts:
            _write_empty_status(y, cfg)
            continue
        out = os.path.join(cfg["output_dir"], SUBDIR)
        t7 = pd.DataFrame([r for p in parts for r in p["bins_1d"]])
        t8 = pd.DataFrame([r for p in parts for r in p["bins_2d"]])
        t9 = pd.DataFrame([r for p in parts for r in p["bins_cot"]])
        ts = pd.DataFrame([p["summary"] for p in parts]).sort_values(["dataset", "vza"])
        for df, name in ((t7, "T7_binned_reliability"), (t8, "T8_joint_ale_epi"),
                         (t9, "T9_uncertainty_vs_cot"), (ts, "T10_binned_summary")):
            if len(df):
                df.to_csv(os.path.join(out, name + ".csv"), index=False)
        ref = cfg.get("reference_dataset", "baseline_10.5h")
        fdir = os.path.join(out, "figures")
        os.makedirs(fdir, exist_ok=True)
        for ds in sorted(t7.dataset.unique()) if len(t7) else []:
            _fig_binned(t7[t7.dataset == ds], ds, fdir)
        focus = [a for a in args.example_angles]
        if len(t8):
            _fig_joint(t8[(t8.dataset == ref) & (t8.vza.isin(focus))], ref, fdir)
        if len(t9):
            _fig_cot(t9[t9.dataset.isin([ref] + [d for d in t9.dataset.unique() if d != ref])], ref, fdir)
        mode = cloud_mask_mode(cfg.get("analysis", {}))
        used = sorted({"true" if p["summary"].get("cloud_mask") in ("true_cot", "true") else "union"
                       for p in parts})
        if used != [mode]:
            print(f"[WARN] {os.path.basename(y)}: parts use cloud_mask {used} but the config says '{mode}'; "
                  "rerun --stage bins --overwrite for a consistent set")
        _status(ts, t7, t9, ref, out, os.path.basename(y), "/".join(used))
        print(f"[summarize] {os.path.basename(y)} -> {out}")


def _fig_binned(d, ds, fdir):
    angles = sorted(d.vza.unique())
    cmap = plt.get_cmap("viridis")
    col = {a: cmap(0.9 * i / max(len(angles) - 1, 1)) for i, a in enumerate(angles)}
    fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 4.4), constrained_layout=True)
    for c, (comp, title) in enumerate(COMPONENTS):
        for a in angles:
            e = d[(d.vza == a) & (d.binned_by == comp)].sort_values("bin")
            if e.empty:
                continue
            axs[0, c].plot(e[f"RMV_{comp}"], e.RMSE, "o-", ms=2.5, color=col[a], label=_vza_label(a))
            axs[1, c].plot(e[f"RMV_{comp}"], e.cov80, "o-", ms=2.5, color=col[a])
        hi = np.nanmax(d[d.binned_by == comp][[f"RMV_{comp}", "RMSE"]].to_numpy()) if len(d) else 1
        lo = np.nanmin(d[d.binned_by == comp][f"RMV_{comp}"].to_numpy()) if len(d) else 1e-3
        for r in range(2):
            if hi / max(lo, 1e-9) > 100:
                axs[r, c].set_xscale("log")
        if hi / max(lo, 1e-9) > 100:
            axs[0, c].set_yscale("log")
        if comp == "tot":
            axs[0, c].plot([max(lo, 1e-3), hi], [max(lo, 1e-3), hi], color="0.6", lw=0.8, zorder=0)
        axs[1, c].axhline(0.8, color="0.6", lw=0.8, ls="--", zorder=0)
        axs[0, c].set_title(f"Binned by {title.lower()} std")
        axs[1, c].set(xlabel=f"RMV of {title.lower()} std [COT]", ylim=(0, 1.02))
    axs[0, 0].set_ylabel("RMSE [COT]")
    axs[1, 0].set_ylabel("80% interval coverage")
    axs[0, 0].legend(frameon=False, fontsize=6, ncol=2)
    fig.suptitle(f"Error-uncertainty reliability, {ds}")
    fig.savefig(os.path.join(fdir, f"F11_binned_reliability_{ds}.png"), dpi=200)
    fig.savefig(os.path.join(fdir, f"F11_binned_reliability_{ds}.pdf"))
    plt.close(fig)


def _fig_joint(d, ref, fdir):
    angles = sorted(d.vza.unique())
    if not angles:
        return
    fig, axs = plt.subplots(2, len(angles), figsize=(WIDTH, 4.2), squeeze=False, constrained_layout=True)
    for c, a in enumerate(angles):
        e = d[d.vza == a]
        for r, (col, cmap, lim) in enumerate((("cov80", "RdBu", (0.5, 1.0)), ("RMSE", "magma", (None, None)))):
            pv = e.pivot(index="epi_bin", columns="ale_bin", values=col)
            im = axs[r, c].imshow(pv.to_numpy(), origin="lower", cmap=cmap, vmin=lim[0], vmax=lim[1])
            axs[r, c].set(xlabel="aleatoric std bin", ylabel="epistemic std bin" if c == 0 else "")
            fig.colorbar(im, ax=axs[r, c], shrink=0.8, label=col if c == len(angles) - 1 else None)
        axs[0, c].set_title(_vza_label(a))
    fig.suptitle(f"Joint aleatoric x epistemic bins, {ref} (top: 80% coverage, bottom: RMSE)")
    fig.savefig(os.path.join(fdir, "F12_joint_ale_epi.png"), dpi=200)
    fig.savefig(os.path.join(fdir, "F12_joint_ale_epi.pdf"))
    plt.close(fig)


def _fig_cot(d, ref, fdir):
    dss = [ref] + sorted(x for x in d.dataset.unique() if x != ref)
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.6), constrained_layout=True)
    for ds in dss:
        e = d[d.dataset == ds].groupby("cot_bin").agg(y=("y_med", "median"), a=("ale_std_med", "median"),
                                                       ep=("epi_std_med", "median"))
        lw = 1.8 if ds == ref else 1.0
        axs[0].plot(e.y, e.a, "o-", ms=2.5, lw=lw, label=ds)
        axs[1].plot(e.y, e.ep, "o-", ms=2.5, lw=lw, label=ds)
    for ax, t in zip(axs, ("Aleatoric", "Epistemic")):
        ax.set(xscale="log", yscale="log", xlabel="true COT (bin median)", ylabel=f"median {t.lower()} std [COT]",
               title=f"{t} std vs COT (median over views)")
    axs[0].legend(frameon=False, fontsize=6)
    fig.savefig(os.path.join(fdir, "F13_uncertainty_vs_cot.png"), dpi=200)
    fig.savefig(os.path.join(fdir, "F13_uncertainty_vs_cot.pdf"))
    plt.close(fig)


def _status(ts, t7, t9, ref, out, cfg_name, mask="union"):
    desc = "true COT >= threshold" if mask == "true" else "true or predicted COT >= threshold"
    L = [f"# Binned reliability: {cfg_name}", "", f"Cloudy pixels: {desc} (analysis.cloud_mask={mask}).", ""]
    if ts.empty:
        L.append("No parts.")
    else:
        g = ts.groupby("dataset")
        L += ["Medians over view angles (cloudy pixels).", "",
              "| dataset | epi frac | rho(abs err, tot std) | rho(abs err, ale) | rho(abs err, epi) | monotone RMSE "
              "tot / ale / epi | cov80 range (tot bins) | rho(ale, COT) | rho(epi, COT) | rho(ale, epi) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for ds, e in g:
            med = e.median(numeric_only=True)
            L.append(f"| {ds} | {med.epi_frac:.3f} | {med.spearman_tot:.2f} | {med.spearman_ale:.2f} | "
                     f"{med.spearman_epi:.2f} | {med.get('monotone_rmse_tot', np.nan):.2f} / "
                     f"{med.get('monotone_rmse_ale', np.nan):.2f} / {med.get('monotone_rmse_epi', np.nan):.2f} | "
                     f"{med.get('cov80_min_tot', np.nan):.2f}-{med.get('cov80_max_tot', np.nan):.2f} | "
                     f"{med.corr_ale_cot:.2f} | {med.corr_epi_cot:.2f} | {med.corr_ale_epi:.2f} |")
        L += ["", "Reading guide:",
              "- monotone RMSE close to 1: error rises steadily with the binned uncertainty (a usable ranking).",
              "- cov80 range close to 0.8 in every bin: calibration holds conditionally, not only on average.",
              "- rho(ale, COT) > 0: aleatoric spread grows toward high COT (saturation), as expected.",
              "- epistemic in the rarest COT bins vs the middle bins (T9): expected to be larger if the epistemic "
              "term tracks data density; with a small epi frac this test has little power.",
              "- rho(ale, epi) near 1: the two components carry largely the same ranking; F12 separates them.", ""]
        if len(t9):
            e = t9[t9.dataset == ref]
            if len(e):
                q = e.groupby("cot_bin")[["y_med", "ale_std_med", "epi_std_med", "pixel_share"]].median()
                L += [f"Uncertainty vs true COT, {ref} (median over views):", "",
                      "| COT bin | COT median | ale std | epi std |", "|---|---|---|---|"]
                for k, r in q.iterrows():
                    L.append(f"| {k} | {r.y_med:.3g} | {r.ale_std_med:.3g} | {r.epi_std_med:.3g} |")
    with open(os.path.join(out, "BINNED_STATUS.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-y", "--yaml", nargs="+", required=True, help="uq_eval configs used by run_uq_analysis.py")
    p.add_argument("--stage", choices=["bins", "summarize", "all", "list"], default="all")
    p.add_argument("--datasets", nargs="*", default=None, help="restrict to these datasets (default: all in config)")
    p.add_argument("--n-bins", type=int, default=10)
    p.add_argument("--n-joint", type=int, default=5, help="bins per axis of the aleatoric x epistemic grid")
    p.add_argument("--examples", type=int, default=2, help="example patches per (component, bin level); 0 = none")
    p.add_argument("--example-angles", type=float, nargs="*", default=[0.0, -26.1, 26.1])
    p.add_argument("--example-datasets", nargs="*", default=["baseline_10.5h", "test_30h", "AOD0_WIND05"])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shard", default=None, help="i/n: run every n-th task starting at i (SLURM arrays)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    tasks = build_tasks(args.yaml, args.datasets) if args.stage in ("bins", "all", "list") else []
    if args.stage == "list":
        for i, t in enumerate(tasks):
            done = "done" if os.path.exists(_part_path(t)) else "todo"
            print(f"{i:4d} {done} {t['tag']} {t['rec']['dataset']} vza={float(t['rec']['angle']):+.1f}")
        print(f"{len(tasks)} task(s)")
        return
    if args.stage in ("bins", "all"):
        stage_bins(tasks, args)
    if args.stage in ("summarize", "all"):
        summarize(args.yaml, args)


if __name__ == "__main__":
    main()
