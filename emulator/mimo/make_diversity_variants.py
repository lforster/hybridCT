#!/usr/bin/env python
"""Diversity-loss retraining demo: retrain deployed MIMO networks with a member-diversity term and
evaluate them end to end (train -> deploy -> recalibrate -> UQ -> compare -> decision table + figure).

    python make_diversity_variants.py -y config/diversity_40m.yaml --stage setup
    python make_diversity_variants.py -y config/diversity_40m.yaml --stage train --task 3      # one GPU task
    python make_diversity_variants.py -y config/diversity_40m.yaml --stage deploy recal uq      # GPU
    python make_diversity_variants.py -y config/diversity_40m.yaml --stage compare summary     # CPU
    python make_diversity_variants.py -y config/diversity_40m.yaml --stage all

For every base network (default: multiangle, nadir) the deployed sweep trial's full training config is
retrained once per variant. All retrained variants share one seed (rng_seed + seed_offset), so the
``ctrl`` variant (no diversity term) separates the effect of the loss from retraining noise; the
deployed network is evaluated alongside as ``<base>``. The diversity term is
``pyct/mimo_unet.diversity_penalty`` (config keys ``mimo_diversity_*``):

  ncl           scale-normalised negative-correlation penalty (bounded by ``mimo_diversity_cap``)
  spread_floor  hinge that keeps the epistemic variance >= ``mimo_diversity_target`` x ensemble-mean MSE

Outputs (relative to emulator/mimo):
  <checkpoint_root>/<base>/runs/<variant>/     training runs (resumable; finished runs are skipped)
  <deploy_root>/<base>_<variant>/            deployed checkpoint + scalers + calibration.json
  <eval_config_dir>/config_<base>_<variant>_mimo_evaluate.yaml
  <output_dir>/config/                       recalibration / UQ / compare yamls
  <output_dir>/uq/<tag>_{raw,cal}/           run_uq_analysis.py outputs
  <output_dir>/compare_<base>/               compare_uq_runs.py outputs
  <output_dir>/D_diversity.csv, D_decision.csv, F_diversity.{pdf,png}, DIVERSITY_STATUS.md

Every stage warns and skips missing inputs; a failed stage writes <output_dir>/_FAILED.<stage>.txt.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (_REPO, HERE, os.path.join(HERE, "pyct")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import run_followup_tests as F  # noqa: E402

warn, ryaml, wyaml, run, missing, done = F.warn, F.ryaml, F.wyaml, F.run, F.missing, F.done

DEFAULTS: Dict[str, Any] = {
    "output_dir": "output/diversity_40m",
    "deploy_yaml": "config/deploy_40m.yaml",
    "checkpoint_root": "output/diversity_40m/train",
    "deploy_root": "artifacts/mimo_unet/deployed_40m_div",
    "eval_config_dir": "config/deployed_40m_div",
    "bases": ["multiangle", "nadir"],
    "seed_offset": 1,
    "train_overrides": {},
    "variants": {"ctrl": {"mimo_diversity_loss": "none"},
                 "ncl010": {"mimo_diversity_loss": "ncl", "mimo_diversity_weight": 0.1},
                 "ncl030": {"mimo_diversity_loss": "ncl", "mimo_diversity_weight": 0.3},
                 "floor025": {"mimo_diversity_loss": "spread_floor", "mimo_diversity_weight": 1.0,
                              "mimo_diversity_target": 0.25},
                 "floor050": {"mimo_diversity_loss": "spread_floor", "mimo_diversity_weight": 1.0,
                              "mimo_diversity_target": 0.5}},
    "uq_templates": {"single": "config/uq_eval_40m_single_{kind}.yaml",
                     "multi": "config/uq_eval_40m_multi_{kind}.yaml"},
    "recal_template": "config/recalibration_40m.yaml",
    "compare_template": "config/compare_40m.yaml",
    "exclude_datasets": ["AOD0_WIND20"],
    "datasets": None,                                  # null = all datasets of the UQ template
    "reference": "baseline_10.5h",
    "plot_datasets": ["test_30h", "baseline_10.5h", "SZA50", "AOD0_WIND05"],
    "decision": {"min_auroc_gain": 0.03, "max_rmse_increase": 0.05, "max_crps_increase": 0.05},
    "formats": ["pdf", "png"],
}
STAGES = ["setup", "train", "deploy", "recal", "uq", "compare", "summary"]
GPU_STAGES = {"train", "deploy", "recal", "uq"}


def group_of(base: str) -> str:
    return "multi" if base.startswith("multi") else "single"


def out(C, *p) -> str:
    return os.path.join(C["output_dir"], *p)


def plan_path(C) -> str:
    return out(C, "plan.csv")


def load_plan(C) -> Optional[pd.DataFrame]:
    p = plan_path(C)
    if missing(p):
        warn(f"{p} not found; run --stage setup first")
        return None
    return pd.read_csv(p, dtype={"base": str, "variant": str, "tag": str})


# --------------------------------------------------------------------------- #
def _deployed_run(dcfg: Dict, base: str) -> Optional[Dict]:
    """run_summary.json of the deployed sweep trial of ``base``."""
    ev_p = F.eval_cfg_path(dcfg, base)
    if missing(ev_p):
        warn(f"setup: {ev_p} not found; {base} skipped")
        return None
    ev = ryaml(ev_p)
    src = ev.get("deployed_from") or {}
    spath, runs = src.get("sweep_config"), src.get("runs") or []
    if src.get("clamp_of"):
        warn(f"setup: {ev_p} is a clamp variant of {src['clamp_of']}; using that network's trial")
    if not spath or not runs or missing(spath):
        warn(f"setup: {ev_p} has no deployed_from sweep_config/runs; {base} skipped")
        return None
    sc = ryaml(spath)
    f = os.path.join(sc["checkpoint_path"], "runs", runs[0], "run_summary.json")
    if missing(f):
        warn(f"setup: {f} not found; {base} skipped")
        return None
    with open(f) as fh:
        s = json.load(fh)
    if not isinstance(s.get("config"), dict) or not s.get("data_dir"):
        warn(f"setup: {f} lacks the training config / data_dir; {base} skipped")
        return None
    s.update(_sweep_config=spath, _eval_config=ev_p, _run=runs[0])
    return s


def stage_setup(C, force):
    if missing(C["deploy_yaml"]):
        warn(f"setup: {C['deploy_yaml']} not found; skipped")
        return
    dcfg = ryaml(C["deploy_yaml"])
    rows = []
    for base in C["bases"]:
        s = _deployed_run(dcfg, base)
        if s is None:
            continue
        rows.append({"base": base, "variant": "deployed", "tag": base, "task": -1, "train_yaml": "",
                     "eval_config": s["_eval_config"], "sweep_config": s["_sweep_config"], "source_run": s["_run"]})
        cfg0 = copy.deepcopy(s["config"])
        for k in ("sweep", "_cloud_threshold_scaled", "run_name", "model_checkpoint_paths"):
            cfg0.pop(k, None)
        cfg0["out_dir"] = os.path.dirname(os.path.abspath(s["data_dir"]).rstrip("/"))  # same hashed data cache
        cfg0["checkpoint_path"] = os.path.join(C["checkpoint_root"], base)
        cfg0["use_wandb"], cfg0["run_tune"], cfg0["resume"] = False, False, True
        cfg0["rng_seed"] = int(cfg0.get("rng_seed", 1)) + int(C["seed_offset"])
        cfg0.update(C.get("train_overrides") or {})
        for v, over in C["variants"].items():
            c = dict(cfg0, **over)
            c["model_dir"] = os.path.join(C["checkpoint_root"], base, "export", v) + "/"
            y = wyaml(c, out(C, "config", "train", f"train_{base}_{v}.yaml"),
                      f"# {base} retrained as '{v}' (make_diversity_variants.py; source trial {s['_run']})")
            rows.append({"base": base, "variant": v, "tag": f"{base}_{v}", "task": 0, "train_yaml": y,
                         "eval_config": os.path.join(C["eval_config_dir"], f"config_{base}_{v}_mimo_evaluate.yaml"),
                         "sweep_config": s["_sweep_config"], "source_run": s["_run"]})
    if not rows:
        warn("setup: no base network could be configured")
        return
    t = pd.DataFrame(rows)
    tr = t.variant != "deployed"
    t.loc[tr, "task"] = np.arange(int(tr.sum()))
    os.makedirs(C["output_dir"], exist_ok=True)
    t.to_csv(plan_path(C), index=False)
    print(t[["base", "variant", "tag", "task"]].to_string(index=False))
    print(f"[setup] {int(tr.sum())} training tasks -> {plan_path(C)}")


def _summary(C, base, variant) -> Optional[Dict]:
    f = os.path.join(C["checkpoint_root"], base, "runs", variant, "run_summary.json")
    if missing(f):
        return None
    try:
        with open(f) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def stage_train(C, force, task: Optional[int] = None, exec_: bool = False):
    t = load_plan(C)
    if t is None:
        return
    t = t[t.variant != "deployed"]
    if task is not None:
        t = t[t.task == task]
        if t.empty:
            warn(f"train: task {task} is not in the plan; nothing to do")
            return
    for r in t.itertuples():
        s = _summary(C, r.base, r.variant)
        if s and s.get("status") == "finished" and not force:
            print(f"[skip] {r.tag}: training finished (best epoch {s.get('best_epoch')})")
            continue
        if missing(r.train_yaml):
            warn(f"train: {r.train_yaml} not found; {r.tag} skipped")
            continue
        cmd = [sys.executable, os.path.join("pyct", "train_cloud.py"), "-y", r.train_yaml, "--run-name", r.variant]
        if exec_ and task is not None:
            # replace this process so SLURM's SIGUSR1 reaches Lightning (auto-requeue + resume)
            print("[exec] " + " ".join(cmd), flush=True)
            sys.stdout.flush()
            os.execv(sys.executable, cmd)
        run(cmd)


def stage_deploy(C, force):
    from emulator.mimo.select_and_deploy import deploy_one
    t = load_plan(C)
    if t is None:
        return
    dcfg = dict(ryaml(C["deploy_yaml"]), deploy_root=C["deploy_root"], eval_config_dir=C["eval_config_dir"])
    for r in t[t.variant != "deployed"].itertuples():
        s = _summary(C, r.base, r.variant)
        if not s or s.get("status") != "finished" or missing(str(s.get("best_checkpoint", ""))):
            warn(f"deploy: {r.tag} has no finished training run; skipped")
            continue
        ev = r.eval_config
        if not force and os.path.exists(ev) and os.path.getmtime(ev) >= os.path.getmtime(s["best_checkpoint"]):
            print(f"[skip] {ev} is up to date")
            continue
        s["run_name"] = r.variant
        stale = os.path.join(C["deploy_root"], r.tag, "calibration.json")
        if os.path.exists(stale):                      # new checkpoint -> refit the recalibration
            os.replace(stale, stale + ".stale")
        info = deploy_one(r.tag, r.sweep_config, pd.DataFrame([{"run": r.variant, "score": s.get("best_score")}]),
                          [s], dcfg, dry=False)
        e = ryaml(info["eval_config"])
        e["deployed_from"] = dict(e.get("deployed_from") or {}, diversity_variant=r.variant,
                                  diversity={k: v for k, v in C["variants"].get(r.variant, {}).items()},
                                  source_run=r.source_run)
        wyaml(e, info["eval_config"], f"# {r.tag}: diversity-loss retraining (make_diversity_variants.py)")


def _deployed(C, t) -> pd.DataFrame:
    ok = t.eval_config.map(lambda p: isinstance(p, str) and os.path.exists(p))
    for r in t[~ok].itertuples():
        warn(f"{r.tag}: {r.eval_config} not found (not trained / deployed yet); left out")
    return t[ok]


def stage_recal(C, force):
    t = load_plan(C)
    if t is None:
        return
    t = _deployed(C, t)
    if t.empty or missing(C["recal_template"]):
        warn("recal: nothing deployed or no recalibration template; skipped")
        return
    rc = ryaml(C["recal_template"])
    rc["output_dir"] = out(C, "recalibration")
    rc["models"] = [{"group": group_of(r.base), "tag": r.tag, "config": r.eval_config} for r in t.itertuples()]
    y = wyaml(rc, out(C, "config", "recalibration.yaml"))
    run([sys.executable, "recalibrate.py", "-y", y] + ([] if force else ["--skip-existing"]))


def _uq_yaml(C, r, kind) -> Optional[str]:
    tp = C["uq_templates"][group_of(r.base)].format(kind=kind)
    if missing(tp):
        warn(f"uq: {tp} not found; {r.tag}_{kind} skipped")
        return None
    u = ryaml(tp)
    u["output_dir"] = out(C, "uq", f"{r.tag}_{kind}")
    u["models"] = [{"config": r.eval_config}]
    drop, keep = set(C.get("exclude_datasets") or []), C.get("datasets")
    u["datasets"] = [d for d in u.get("datasets", []) if d["name"] not in drop and (not keep or d["name"] in keep)]
    u.pop("noise_dataset", None)
    u["noise_levels"] = [0.0]
    return wyaml(u, out(C, "config", f"uq_{r.tag}_{kind}.yaml"))


def stage_uq(C, force):
    t = load_plan(C)
    if t is None:
        return
    for r in _deployed(C, t).itertuples():
        for kind in ("raw", "cal"):
            y = _uq_yaml(C, r, kind)
            if not y:
                continue
            t1 = out(C, "uq", f"{r.tag}_{kind}", "tables", "T1_overall.csv")
            ev = ryaml(r.eval_config)
            deps = [r.eval_config, os.path.join(ev.get("model_dir", ""), ev.get("state_dict", "cloud_unet.ckpt"))]
            if kind == "cal":
                deps.append(ev.get("calibration_file") or os.path.join(ev.get("model_dir", ""), "calibration.json"))
            newer = os.path.exists(t1) and any(os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(t1)
                                               for p in deps)
            if not force and os.path.exists(t1) and not newer:
                print(f"[skip] {r.tag}_{kind}: UQ tables up to date")
                continue
            run([sys.executable, "run_uq_analysis.py", "-y", y] + (["--overwrite"] if force or newer else []))


def stage_compare(C, force):
    t = load_plan(C)
    if t is None or missing(C["compare_template"]):
        warn("compare: no plan or compare template; skipped")
        return
    for base, g in t.groupby("base", sort=False):
        runs = {f"{r.tag}_{k}": out(C, "uq", f"{r.tag}_{k}") for r in g.itertuples() for k in ("raw", "cal")
                if os.path.exists(out(C, "uq", f"{r.tag}_{k}", "tables", "T1_overall.csv"))}
        if len(runs) < 2:
            warn(f"compare: {base} has {len(runs)} evaluated run(s); skipped")
            continue
        c = ryaml(C["compare_template"])
        c.update(runs=runs, case_studies={}, deterministic=[], output_dir=out(C, f"compare_{base}"),
                 plot_datasets=[d for d in C["plot_datasets"] if d not in set(C.get("exclude_datasets") or [])])
        y = wyaml(c, out(C, "config", f"compare_{base}.yaml"))
        run([sys.executable, "compare_uq_runs.py", "-y", y])


# --------------------------------------------------------------------------- #
def collect(C, t: pd.DataFrame) -> pd.DataFrame:
    """Per tag x kind x dataset (cloudy, averaged over view angles) + epistemic OOD AUROC + training stats."""
    rows = []
    for r in t.itertuples():
        s = _summary(C, r.base, r.variant) if r.variant != "deployed" else None
        bm = (s or {}).get("best_metrics") or {}
        for kind in ("raw", "cal"):
            d = out(C, "uq", f"{r.tag}_{kind}", "tables")
            f1 = os.path.join(d, "T1_overall.csv")
            if missing(f1):
                continue
            t1 = pd.read_csv(f1)
            t1 = t1[t1.subset == "cloudy"] if "subset" in t1 else t1
            cols = [c for c in ("RMSE", "CRPS", "NLL", "ECE", "cov80", "width80", "std_epi", "std_ale", "epi_frac",
                                "spearman_std_abs_err") if c in t1]
            g = t1.groupby("dataset")[cols].mean()
            au = {}
            f2 = os.path.join(d, "T2_ood_shift.csv")
            if os.path.exists(f2):
                t2 = pd.read_csv(f2)
                for comp in ("epi", "tot"):
                    x = t2[t2.component == comp]
                    if len(x) and "AUROC" in x:
                        au[comp] = x.groupby("dataset").AUROC.mean()
            for ds, x in g.iterrows():
                row = {"base": r.base, "variant": r.variant, "tag": r.tag, "kind": kind, "dataset": ds, **x.to_dict()}
                for comp, a in au.items():
                    row[f"AUROC_{comp}"] = float(a.get(ds, np.nan))
                for k in ("val_nll_mixture_cloudy", "metric_val/epi_frac_cloudy", "metric_val/spread_skill_cloudy",
                          "metric_val/mse_cloudy"):
                    if k in bm:
                        row["train_" + k.split("/")[-1]] = bm[k]
                row["best_epoch"] = (s or {}).get("best_epoch")
                rows.append(row)
    return pd.DataFrame(rows)


def decision(C, d: pd.DataFrame) -> pd.DataFrame:
    """Calibrated runs vs the retrained control (same seed, no diversity term) of the same base."""
    P = C["decision"]
    cal = d[d.kind == "cal"]
    ood = cal[~cal.dataset.isin([C["reference"], "test_30h"])]
    agg = {"RMSE": ("RMSE", "mean"), "CRPS": ("CRPS", "mean"), "cov80": ("cov80", "mean"),
           "epi_frac": ("epi_frac", "mean")}
    if "AUROC_epi" in ood:
        agg["AUROC_epi_ood"] = ("AUROC_epi", "mean")
    a = ood.groupby(["base", "variant", "tag"]).agg(**agg).reset_index()
    ref_rows = cal[cal.dataset == C["reference"]].set_index("tag")
    a["RMSE_ref"] = a.tag.map(ref_rows.RMSE) if "RMSE" in ref_rows else np.nan
    a["epi_frac_ref"] = a.tag.map(ref_rows.epi_frac) if "epi_frac" in ref_rows else np.nan
    t30 = cal[cal.dataset == "test_30h"].set_index("tag")
    for c in ("RMSE", "CRPS", "cov80"):
        if c in t30:
            a[f"{c}_test30h"] = a.tag.map(t30[c])
    out_rows = []
    for base, g in a.groupby("base", sort=False):
        ctrl = g[g.variant == "ctrl"]
        if ctrl.empty:
            warn(f"decision: {base} has no evaluated ctrl run; deltas left empty")
        c0 = ctrl.iloc[0] if len(ctrl) else None
        for _, x in g.iterrows():
            r = x.to_dict()
            if c0 is not None:
                for c in ("RMSE", "CRPS", "epi_frac", "AUROC_epi_ood", "RMSE_ref", "RMSE_test30h", "CRPS_test30h"):
                    if c in x and np.isfinite(x[c]) and np.isfinite(c0.get(c, np.nan)):
                        r[f"d_{c}"] = x[c] - c0[c] if c.startswith(("AUROC", "epi")) else x[c] / c0[c] - 1
                if x.variant in ("ctrl", "deployed"):
                    r["verdict"] = "reference"
                else:
                    gain = r.get("d_AUROC_epi_ood", np.nan)
                    worse = [f"{c} +{100 * r[f'd_{c}']:.0f}%" for c, lim in (("RMSE", P["max_rmse_increase"]),
                                                                              ("CRPS", P["max_crps_increase"]))
                             if np.isfinite(r.get(f"d_{c}", np.nan)) and r[f"d_{c}"] > lim]
                    if not np.isfinite(gain):
                        r["verdict"] = "no OOD AUROC"
                    elif gain >= P["min_auroc_gain"] and not worse:
                        r["verdict"] = "helps"
                    elif gain >= P["min_auroc_gain"]:
                        r["verdict"] = "better OOD flagging, but " + ", ".join(worse)
                    else:
                        r["verdict"] = "no gain" + (f" ({', '.join(worse)})" if worse else "")
            out_rows.append(r)
    return pd.DataFrame(out_rows)


def figure(C, d: pd.DataFrame, dec: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bases = list(dict.fromkeys(dec.base))
    cols = [("epi_frac", "epistemic fraction (OOD, cloudy)"), ("AUROC_epi_ood", "OOD AUROC, epistemic std"),
            ("CRPS", "CRPS, calibrated (OOD)")]
    cols = [c for c in cols if c[0] in dec]
    fig, ax = plt.subplots(len(bases), len(cols), figsize=(2.4 * len(cols), 1.9 * len(bases) + 0.4),
                           squeeze=False, constrained_layout=True)
    for i, b in enumerate(bases):
        g = dec[dec.base == b]
        order = ["deployed", "ctrl"] + [v for v in g.variant if v not in ("deployed", "ctrl")]
        g = g.set_index("variant").reindex([v for v in order if v in set(g.variant)])
        for j, (c, lab) in enumerate(cols):
            col = ["0.55" if v in ("deployed", "ctrl") else "C0" for v in g.index]
            ax[i, j].bar(range(len(g)), g[c], color=col)
            ax[i, j].set_xticks(range(len(g)), g.index, rotation=45, ha="right", fontsize=7)
            ax[i, j].set_title(f"{b}: {lab}" if j == 0 else lab, fontsize=8)
            if c.startswith("AUROC"):
                ax[i, j].axhline(0.5, color="k", lw=0.6, ls=":")
                ax[i, j].set_ylim(0.4, 1.0)
            ax[i, j].tick_params(labelsize=7)
            ax[i, j].spines[["top", "right"]].set_visible(False)
    for ext in C["formats"]:
        fig.savefig(out(C, f"F_diversity.{ext}"), dpi=200)
    plt.close(fig)


def stage_summary(C, force):
    t = load_plan(C)
    if t is None:
        return
    d = collect(C, t)
    if d.empty:
        warn("summary: no UQ results yet")
        return
    d.to_csv(out(C, "D_diversity.csv"), index=False)
    dec = decision(C, d)
    dec.to_csv(out(C, "D_decision.csv"), index=False)
    try:
        figure(C, d, dec)
    except Exception as e:  # noqa: BLE001  (figure is optional)
        warn(f"summary: figure skipped ({e!r})")
    show = [c for c in ("base", "variant", "RMSE", "CRPS", "cov80", "epi_frac", "AUROC_epi_ood", "d_RMSE",
                        "d_CRPS", "d_AUROC_epi_ood", "RMSE_test30h", "verdict") if c in dec]
    fails = sorted(glob.glob(out(C, "_FAILED.*.txt")))
    trained = [f"{r.tag}: {(_summary(C, r.base, r.variant) or {}).get('status', 'not started')}"
               for r in t[t.variant != "deployed"].itertuples()]
    with open(out(C, "DIVERSITY_STATUS.md"), "w") as f:
        f.write("# Diversity-loss retraining demo\n\n")
        f.write("Failed stages: " + (", ".join(os.path.basename(x)[8:-4] for x in fails) if fails else "none") + "\n\n")
        f.write("Training runs:\n\n" + "\n".join(f"- {x}" for x in trained) + "\n\n")
        f.write("Calibrated runs on the OOD sets (mean over datasets and view angles, cloudy pixels); deltas vs the "
                "retrained control with the same seed. AUROC_epi_ood = AUROC of the epistemic std against "
                f"{C['reference']}.\n\n```\n{dec[show].round(3).to_string(index=False)}\n```\n")
    print(dec[show].round(3).to_string(index=False))
    print(f"[summary] -> {out(C, 'DIVERSITY_STATUS.md')}")


FUN = {"setup": stage_setup, "train": stage_train, "deploy": stage_deploy, "recal": stage_recal, "uq": stage_uq,
       "compare": stage_compare, "summary": stage_summary}


def load_config(path):
    C = F.deep_merge(DEFAULTS, ryaml(path) if path and os.path.exists(path) else {})
    if path and os.path.exists(path) and "variants" in (ryaml(path) or {}):
        C["variants"] = ryaml(path)["variants"]          # replace, do not merge, the variant grid
    return C


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", default="config/diversity_40m.yaml")
    ap.add_argument("--stage", nargs="+", default=["all"], choices=STAGES + ["all", "cpu", "gpu"])
    ap.add_argument("--task", type=int, default=None, help="train: run only this plan task (SLURM array index)")
    ap.add_argument("--exec", dest="exec_", action="store_true",
                    help="train --task: exec the training process (SLURM requeue signals reach Lightning)")
    ap.add_argument("--n-tasks", action="store_true", help="print the number of training tasks and exit")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    os.chdir(HERE)
    if a.yaml and not os.path.exists(a.yaml):
        warn(f"{a.yaml} not found; using defaults")
    C = load_config(a.yaml)
    if a.n_tasks:
        print(len(C["bases"]) * len(C["variants"]))
        return
    st = (STAGES if "all" in a.stage else [s for s in STAGES if s not in GPU_STAGES] if "cpu" in a.stage
          else [s for s in STAGES if s in GPU_STAGES] if "gpu" in a.stage else [s for s in STAGES if s in a.stage])
    for s in st:
        print(f"\n===== {s} =====", flush=True)
        try:
            if s == "train":
                stage_train(C, a.force, a.task, a.exec_)
            else:
                FUN[s](C, a.force)
        except Exception as e:  # noqa: BLE001
            warn(f"stage {s} failed: {e!r} (continuing)")
            os.makedirs(C["output_dir"], exist_ok=True)
            with open(out(C, f"_FAILED.{s}{'' if a.task is None else f'.{a.task}'}.txt"), "w") as f:
                f.write(repr(e) + "\n")


if __name__ == "__main__":
    main()
