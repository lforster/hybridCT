"""Diagnose and repair a single deployed network (default n705, VZA -70.5) with up to four variants.

    python make_n705_variants.py --stage setup            # deploy alt trial + write configs
    python make_n705_variants.py --stage recal uq compare # fit, evaluate, compare
    python make_n705_variants.py --stage all
    python make_n705_variants.py --promote n705_t023_clamp   # after inspecting the comparison

Variants (tags):
  <base>                 deployed model as is (existing eval config and calibration.json)
  <base>_clamp           same checkpoint, physical clamp of member loc/scale (``output_clamp``)
  <base>_<run>           next-best sweep trial (default: rank 2 on the leaderboard), deployed
                         with select_and_deploy.deploy_one to <deploy_root>/<base>_<run>/
  <base>_<run>_clamp     next-best trial + clamp

Outputs (paths relative to emulator/mimo):
  config/<base>_variants/{recalibration.yaml, uq_<variant>_{raw,cal}.yaml, compare.yaml}
  config/deployed_40m/config_<variant>_mimo_evaluate.yaml
  output/recalibration_40m_<base>v/   output/uq_eval_40m_<base>v/<variant>_{raw,cal}/
  output/compare_40m_<base>v/        (C1-C4 tables, F_compare_vs_vza) + V_decision.csv

Missing inputs (sweep runs, checkpoints, scene files) are skipped with a warning.
``--promote`` copies a variant's eval config over config_<base>_mimo_evaluate.yaml (the original
is kept as config_<base>_mimo_evaluate.orig.yaml); then rerun recal/uq/merge/case/compare with
``./run_pipeline_40m.sh resume``.
"""
from __future__ import annotations

import argparse
import copy
import os
import shutil
import subprocess
import sys

import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (_REPO, os.path.join(HERE, "pyct")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CLAMP_DEFAULT = {"loc_min": 0.0, "loc_max": "auto", "loc_max_factor": 1.5,
                 "scale_max": "auto", "scale_max_frac": 0.25}


def warn(msg):
    print(f"[WARN] {msg}", flush=True)


def ryaml(p):
    with open(p) as f:
        return yaml.safe_load(f) or {}


def wyaml(obj, p, header=""):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        if header:
            f.write(header.rstrip() + "\n")
        yaml.safe_dump(obj, f, sort_keys=False, default_flow_style=None, width=120)
    print(f"[setup] wrote {p}")


def eval_cfg_path(dcfg, tag):
    return os.path.join(dcfg["eval_config_dir"], f"config_{tag}_mimo_evaluate.yaml")


def pick_alt_run(dcfg, base, run):
    """Return (run_name, leaderboard row) for the requested or rank-2 trial; None if unavailable."""
    lb_path = os.path.join(dcfg["output_dir"], f"leaderboard_{base}.csv")
    if not os.path.exists(lb_path):
        warn(f"{lb_path} not found; cannot pick an alternative trial")
        return None
    lb = pd.read_csv(lb_path)
    lb = lb[(lb.status == "finished") & lb.score.notna()]
    sel = dcfg.get("selection", {})
    lb = lb[lb.best_epoch.fillna(-1) >= sel.get("min_epochs", 0)]
    if sel.get("max_rmse_ratio") and lb.val_rmse_cloudy_cot.notna().any():
        lb = lb[lb.val_rmse_cloudy_cot <= sel["max_rmse_ratio"] * lb.val_rmse_cloudy_cot.min()]
    lb = lb.sort_values("score", ascending=sel.get("mode", "min") == "min").reset_index(drop=True)
    if run:
        hit = lb[lb.run == run]
        if not len(hit):
            warn(f"{run} is not a finished trial passing the filters in {lb_path}")
            return None
        return run, hit.iloc[0]
    if len(lb) < 2:
        warn(f"{base}: fewer than two eligible trials")
        return None
    return lb.iloc[1].run, lb.iloc[1]


def deploy_alt(dcfg, base, run, new_tag, score):
    from emulator.mimo.select_and_deploy import load_summaries, deploy_one
    spath = next((p for p in dcfg["sweep_configs"] if f"config_{base}_mimo_sweep" in os.path.basename(p)), None)
    if spath is None or not os.path.exists(spath):
        warn(f"sweep config for {base} not found; {new_tag} not deployed")
        return None
    runs = load_summaries(ryaml(spath))
    by = {r.get("run_name"): r for r in runs}
    r = by.get(run)
    if r is None or not os.path.exists(str(r.get("best_checkpoint", ""))):
        warn(f"{base}/{run}: run_summary.json or best checkpoint missing; {new_tag} not deployed")
        return None
    chosen = pd.DataFrame([{"run": run, "score": float(score)}])
    info = deploy_one(new_tag, spath, chosen, runs, dcfg, dry=False)
    print(f"[setup] deployed {base}/{run} as {new_tag} -> {info['eval_config']}")
    return info["eval_config"]


def clamp_cfg(dcfg, src_tag, new_tag, clamp):
    src = eval_cfg_path(dcfg, src_tag)
    if not os.path.exists(src):
        warn(f"{src} not found; {new_tag} skipped")
        return None
    ev = ryaml(src)
    dep = os.path.join(dcfg["deploy_root"], new_tag)
    os.makedirs(dep, exist_ok=True)
    ev["output_clamp"] = dict(clamp)
    ev["calibration_file"] = os.path.join(dep, "calibration.json")   # model_dir/checkpoint unchanged
    ev["out_dir"] = dep.rstrip("/") + "/"
    ev["deployed_from"] = dict(ev.get("deployed_from") or {}, clamp_of=src_tag)
    dst = eval_cfg_path(dcfg, new_tag)
    wyaml(ev, dst, f"# {new_tag}: {src_tag} with output_clamp (make_n705_variants.py)")
    return dst


def setup(a, dcfg):
    base = a.base
    variants = {}
    if os.path.exists(eval_cfg_path(dcfg, base)):
        variants[base] = eval_cfg_path(dcfg, base)
    else:
        warn(f"{eval_cfg_path(dcfg, base)} not found; base variant skipped")
    clamp = dict(CLAMP_DEFAULT, **(yaml.safe_load(a.clamp) if a.clamp else {}))
    if base in variants:
        p = clamp_cfg(dcfg, base, f"{base}_clamp", clamp)
        if p:
            variants[f"{base}_clamp"] = p
    alt = pick_alt_run(dcfg, base, a.run)
    if alt:
        run, row = alt
        tag = f"{base}_{run.replace('trial_', 't')}"
        print(f"[setup] alternative trial for {base}: {run} (score {row.score:.4f}, "
              f"val RMSE {row.val_rmse_cloudy_cot:.2f}, params {row.trainable_params / 1e6:.1f}M)")
        p = eval_cfg_path(dcfg, tag) if (a.skip_existing and os.path.exists(eval_cfg_path(dcfg, tag))) \
            else deploy_alt(dcfg, base, run, tag, row.score)
        if p:
            variants[tag] = p
            p2 = clamp_cfg(dcfg, tag, f"{tag}_clamp", clamp)
            if p2:
                variants[f"{tag}_clamp"] = p2
    if not variants:
        warn("no variants could be configured")
        return
    cdir = os.path.join("config", f"{base}_variants")
    rc = ryaml(a.recal_template)
    rc["output_dir"] = f"output/recalibration_40m_{base}v"
    rc["models"] = [{"group": "single", "tag": t, "config": p} for t, p in variants.items()]
    wyaml(rc, os.path.join(cdir, "recalibration.yaml"))
    runs = {}
    for kind in ("raw", "cal"):
        tmpl = ryaml(a.uq_template.format(kind=kind))
        for t, p in variants.items():
            u = copy.deepcopy(tmpl)
            u["output_dir"] = f"output/uq_eval_40m_{base}v/{t}_{kind}"
            u["models"] = [{"config": p}]
            wyaml(u, os.path.join(cdir, f"uq_{t}_{kind}.yaml"))
            runs[f"{t}_{kind}"] = u["output_dir"]
    cmp_ = ryaml(a.compare_template)
    cmp_.update({"runs": runs, "case_studies": {}, "output_dir": f"output/compare_40m_{base}v",
                 "plot_datasets": ["test_30h", "baseline_10.5h", "SZA30", "AOD0_WIND05"]})
    wyaml(cmp_, os.path.join(cdir, "compare.yaml"))
    with open(os.path.join(cdir, "variants.yaml"), "w") as f:
        yaml.safe_dump({"base": base, "variants": variants}, f, sort_keys=False)


def _variants(a):
    p = os.path.join("config", f"{a.base}_variants", "variants.yaml")
    if not os.path.exists(p):
        warn(f"{p} not found; run --stage setup first")
        return {}
    return ryaml(p)["variants"]


def run(cmd):
    print("[run] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        warn(f"exit {r.returncode}: {' '.join(cmd)} (continuing)")
    return r.returncode


def stage_recal(a):
    if _variants(a):
        run([sys.executable, "recalibrate.py", "-y", f"config/{a.base}_variants/recalibration.yaml"]
            + ([] if a.force else ["--skip-existing"]))


def stage_uq(a):
    for t in _variants(a):
        for kind in ("raw", "cal"):
            run([sys.executable, "run_uq_analysis.py", "-y", f"config/{a.base}_variants/uq_{t}_{kind}.yaml"]
                + (["--overwrite"] if a.force else []))


def decision_table(a):
    """Per variant x dataset (cloudy, VZA of the base network): the numbers that decide promotion."""
    f = os.path.join(f"output/compare_40m_{a.base}v", "C1_overall_long.csv")
    if not os.path.exists(f):
        warn(f"{f} not found; decision table skipped")
        return
    d = pd.read_csv(f)
    keep = [c for c in ["variant", "dataset", "vza", "RMSE", "bias", "r", "NLL", "CRPS", "ECE", "cov80",
                        "width80", "std_ale", "std_epi", "epi_frac", "spearman_std_abs_err"] if c in d.columns]
    d = d[keep].sort_values(["dataset", "variant"])
    out = os.path.join(f"output/compare_40m_{a.base}v", "V_decision.csv")
    d.to_csv(out, index=False)
    cal = d[d.variant.str.endswith("_cal")]
    piv = cal.pivot_table(index="variant", columns="dataset", values="CRPS")
    print("\n[decision] calibrated CRPS (lower is better)\n" + piv.round(2).to_string())
    print(f"[decision] full table -> {out}")


def stage_compare(a):
    if _variants(a):
        run([sys.executable, "compare_uq_runs.py", "-y", f"config/{a.base}_variants/compare.yaml"])
        decision_table(a)


def promote(a, dcfg):
    v = _variants(a)
    if a.promote not in v:
        warn(f"{a.promote} is not a configured variant ({list(v)})")
        return
    dst = eval_cfg_path(dcfg, a.base)
    bak = dst.replace(".yaml", ".orig.yaml")
    if a.promote == a.base:
        if os.path.exists(bak):
            shutil.copy(bak, dst)
            _park_caches(a, dst)
            print(f"[promote] restored {dst} from {bak}")
        return
    if not os.path.exists(bak):
        shutil.copy2(dst, bak)
        print(f"[promote] original kept as {bak}")
    shutil.copy(v[a.promote], dst)          # fresh mtime: merge/case see a newer config
    _park_caches(a, dst)
    print(f"[promote] {a.promote} -> {dst}; now run ./run_pipeline_40m.sh resume (recal keeps the variant's "
          f"calibration file; uq recomputes the parked views; merge/case/compare redo what is older)")


def _park_caches(a, eval_cfg):
    """Move the base network's UQ prediction caches aside (they do not track the eval config)."""
    angles = [float(x) for x in (ryaml(eval_cfg).get("angles") or [])]
    for kind in ("raw", "cal"):
        tp = a.uq_template.format(kind=kind)
        if not os.path.exists(tp):
            continue
        u = ryaml(tp)
        cdir = u.get("cache_dir") or os.path.join(u["output_dir"], "cache")
        if not os.path.isdir(cdir):
            continue
        park = os.path.join(cdir, f"_pre_promote_{a.base}")
        keys = [f"__vza{x:+05.1f}__" for x in angles]
        for f in os.listdir(cdir):
            if f.endswith(".npz") and any(k in f for k in keys):
                os.makedirs(park, exist_ok=True)
                shutil.move(os.path.join(cdir, f), os.path.join(park, f))
                print(f"[promote] parked {os.path.join(cdir, f)} -> {park}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="n705")
    ap.add_argument("--run", default=None, help="alternative trial (default: rank 2 after deploy filters)")
    ap.add_argument("--clamp", default=None, help="YAML/JSON overrides for output_clamp, e.g. '{scale_max: 50}'")
    ap.add_argument("--stage", nargs="+", default=["all"], choices=["setup", "recal", "uq", "compare", "all"])
    ap.add_argument("--promote", default=None, help="variant tag to install as the base network's eval config")
    ap.add_argument("--deploy-yaml", default="config/deploy_40m.yaml")
    ap.add_argument("--recal-template", default="config/recalibration_40m.yaml")
    ap.add_argument("--uq-template", default="config/uq_eval_40m_single_{kind}.yaml")
    ap.add_argument("--compare-template", default="config/compare_40m.yaml")
    ap.add_argument("--skip-existing", action="store_true", help="setup: keep an already deployed alt trial")
    ap.add_argument("--force", action="store_true", help="refit calibration and recompute UQ caches")
    a = ap.parse_args()
    os.chdir(HERE)
    dcfg = ryaml(a.deploy_yaml)
    if a.promote:
        promote(a, dcfg)
        return
    st = ["setup", "recal", "uq", "compare"] if "all" in a.stage else a.stage
    if "setup" in st:
        setup(a, dcfg)
    if "recal" in st:
        stage_recal(a)
    if "uq" in st:
        stage_uq(a)
    if "compare" in st:
        stage_compare(a)


if __name__ == "__main__":
    main()
