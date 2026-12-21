"""Synthetic tests for the in-cloud recalibration rerun (no data, no GPU):
    python -m pytest emulator/mimo/test_incloud.py -q
Covers recalibrate.py's cloud_mask pixel selection and fit, make_incloud_configs.py on a temporary
config tree (idempotent, warns and skips missing inputs), the OOD bundle rescaling of
run_release_prep.py, the per-cloud case-config directory, make_fig_manuscript_uq.py and
compare_recalibration.py.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

import emulator.mimo.recalibrate as RC  # noqa: E402
import emulator.mimo.make_incloud_configs as MK  # noqa: E402
import emulator.mimo.run_release_prep as R  # noqa: E402
import emulator.mimo.make_fig_manuscript_uq as FG  # noqa: E402
import emulator.mimo.compare_recalibration as CR  # noqa: E402


# --------------------------------------------------------------------------- #
def _scene(rng, n=96, S=4, fp_frac=0.5):
    """In-cloud pixels with honest Laplace widths; clear sky with false positives predicted at ~0.3."""
    y = np.exp(rng.normal(1.0, 1.0, (n, n))) * (rng.random((n, n)) < 0.3)
    b = 0.3 + 0.2 * y
    loc = y[..., None] + rng.normal(0, 0.1 * (1 + y), (S, n, n)).transpose(1, 2, 0) + rng.laplace(0, b)[..., None]
    fp = (y == 0) & (rng.random((n, n)) < fp_frac)
    loc[fp] = 0.3 + rng.normal(0, 0.01, (int(fp.sum()), S))
    scale = np.repeat(b[..., None], S, -1)
    scale[fp] = 0.02                                      # over-confident false positives (|error| ~ 0.3)
    return {"tau_true": y[..., None], "loc": loc[..., None, :], "scale": scale[..., None, :]}, fp


def test_norm_and_select_mask():
    assert RC.norm_mask(None) == "union" and RC.norm_mask(True) == "true" and RC.norm_mask("true") == "true"
    with pytest.raises(ValueError):
        RC.norm_mask("bogus")
    y, m = np.array([0.0, 0.1, 0.0, np.nan]), np.array([0.2, 0.0, 0.0, 1.0])
    assert RC.select_mask(y, m, 0.05, "union").tolist() == [True, True, False, False]
    assert RC.select_mask(y, m, 0.05, "true").tolist() == [False, True, False, False]


def test_pixels_true_mask_drops_false_positives_and_changes_fit():
    rng = np.random.default_rng(0)
    out, fp = _scene(rng)
    yu, lu, su = RC.pixels(out, 0, 0.05, 10 ** 6, np.random.default_rng(1), "union")
    yt, lt, st = RC.pixels(out, 0, 0.05, 10 ** 6, np.random.default_rng(1), "true")
    n_cloud = int((out["tau_true"][..., 0] >= 0.05).sum())
    assert yt.size == n_cloud and (yt >= 0.05).all()
    assert yu.size >= n_cloud + int(fp.sum()) * 0.99
    fu = RC.fit(yu, lu, su, "laplace", "two_param")
    ft = RC.fit(yt, lt, st, "laplace", "two_param")
    assert np.isfinite(ft[:2]).all() and abs(np.log(ft[0] / fu[0])) > 0.05   # the false positives move the fit


def test_existing_ok_includes_mask(tmp_path):
    fd = {"input_fname": "a.nc", "region": [0.5, 1.0]}
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps({"method": "two_param", "fitted_on": fd, "angles": {"+0.0": {"t_scale": 1.0}}}))      # legacy: no cloud_mask
    assert RC._existing_ok(str(p), fd, "two_param", "union")
    assert not RC._existing_ok(str(p), fd, "two_param", "true")
    p.write_text(json.dumps({"method": "two_param", "fitted_on": fd, "cloud_mask": "true", "angles": {"+0.0": {"t_scale": 1.0}}}))
    assert RC._existing_ok(str(p), fd, "two_param", "true")


# --------------------------------------------------------------------------- #
def _tree(root, tags=("n705", "nadir", "multiangle"), drop_case=None):
    mimo = root / "emulator" / "mimo"
    rec = root / "reconstruction"
    (mimo / "config" / "deployed_40m").mkdir(parents=True)
    (rec / "config").mkdir(parents=True)
    for t in tags:
        md = root / "models" / t
        md.mkdir(parents=True)
        (md / "calibration.json").write_text(json.dumps(
            {"method": "two_param", "angles": {"+0.0": {"t_scale": 2.0, "t_spread": 4.0}}}))
        (mimo / "config" / "deployed_40m" / f"config_{t}_mimo_evaluate.yaml").write_text(yaml.safe_dump(
            {"model_dir": str(md), "calibration_file": str(md / "calibration.json"), "angles": [0.0]}))
    dep = lambda t: f"config/deployed_40m/config_{t}_mimo_evaluate.yaml"
    (mimo / "config" / "recalibration_40m.yaml").write_text(yaml.safe_dump(
        {"output_dir": "output/recalibration_40m", "method": "two_param",
         "models": [{"group": "single", "tag": t, "config": dep(t)} for t in tags + ("ghost",)]}))
    for run in ("single_cal", "multi_cal", "single_raw"):
        (mimo / "config" / f"uq_eval_40m_{run}.yaml").write_text(yaml.safe_dump(
            {"output_dir": f"output/uq_eval_40m/{run}", "model_overrides": {"apply_calibration": True},
             "models": [{"config": dep(t)} for t in tags], "datasets": [{"name": "test_30h"}]}))
    cs = {}
    for net in ("single", "multi"):
        for mk in ("truthmask", "hullmask"):
            if drop_case == (net, mk):
                continue
            (rec / "config" / f"case_study_40m_{net}_cal_{mk}.yaml").write_text(yaml.safe_dump(
                {"time": 30.0, "predicted_file": f"predicted_data/X_MIMO_{net}_40m_toa_cal.nc",
                 "output_dir": f"results/T_{{time:.1f}}h/uq_case_study_40m_{net}_cal_{mk}"}))
            cs[f"{net}_cal_{mk}"] = f"../../reconstruction/results/T_30.0h/uq_case_study_40m_{net}_cal_{mk}"
    (mimo / "config" / "compare_40m.yaml").write_text(yaml.safe_dump(
        {"runs": {"single_raw": "output/uq_eval_40m/single_raw", "single_cal": "output/uq_eval_40m/single_cal",
                  "multi_cal": "output/uq_eval_40m/multi_cal"}, "case_studies": cs, "output_dir": "output/compare_40m"}))
    (mimo / "config" / "release_40m.yaml").write_text(yaml.safe_dump({"output_dir": "output/release_40m"}))
    return mimo, rec


def _run_mk(monkeypatch, mimo, rec, argv=()):
    monkeypatch.setattr(MK, "HERE", str(mimo))
    monkeypatch.setattr(MK, "REC", str(rec))
    return MK.main(list(argv))


def test_make_incloud_configs(tmp_path, monkeypatch, capsys):
    mimo, rec = _tree(tmp_path, drop_case=("multi", "hullmask"))
    assert _run_mk(monkeypatch, mimo, rec) == 0
    log = capsys.readouterr().out
    assert "[WARN]" in log and "ghost" in log and "multi_cal_hullmask" not in log.split("models:")[0].split("[write]")[-1]
    c = yaml.safe_load((mimo / "config/deployed_40m_incloud/config_n705_mimo_evaluate.yaml").read_text())
    assert c["calibration_file"].endswith(os.path.join("n705", "calibration_incloud.json"))
    r = yaml.safe_load((mimo / "config/recalibration_40m_incloud.yaml").read_text())
    assert r["cloud_mask"] == "true" and r["output_dir"] == "output/recalibration_40m_incloud"
    assert [m["tag"] for m in r["models"]] == ["n705", "nadir", "multiangle"]          # ghost dropped
    assert all("deployed_40m_incloud" in m["config"] for m in r["models"])
    u = yaml.safe_load((mimo / "config/uq_eval_40m_incloud_single_cal.yaml").read_text())
    assert u["output_dir"] == "output/uq_eval_40m_incloud/single_cal" and u["cache_dir"].endswith("single_cal/cache")
    ut = yaml.safe_load((mimo / "config/uq_eval_40m_incloud_single_cal_truemask.yaml").read_text())
    assert ut["cache_dir"] == u["cache_dir"] and ut["cache_readonly"] and ut["analysis"]["cloud_mask"] == "true"
    assert not (mimo / "config/uq_eval_40m_incloud_single_raw.yaml").exists()
    k = yaml.safe_load((rec / "config/case_study_40m_incloud_single_cal_hullmask.yaml").read_text())
    assert k["predicted_file"].endswith("_toa_calin.nc") and "uq_case_study_40m_incloud_single_cal_hullmask" in k["output_dir"]
    assert not (rec / "config/case_study_40m_incloud_multi_cal_hullmask.yaml").exists()
    cmp_ = yaml.safe_load((mimo / "config/compare_40m_incloud.yaml").read_text())
    assert cmp_["runs"]["single_raw"] == "output/uq_eval_40m/single_raw"
    assert cmp_["runs"]["single_cal"] == "output/uq_eval_40m_incloud/single_cal"
    assert all("incloud" in v for v in cmp_["case_studies"].values())
    rel = yaml.safe_load((mimo / "config/release_40m_incloud.yaml").read_text())
    assert rel["release_case_dir"] == "release_incloud" and rel["output_dir"] == "output/release_40m_incloud"
    assert set(rel["clouds"]["case_configs"]) == {"single_cal_truthmask", "single_cal_hullmask", "multi_cal_truthmask"}
    assert rel["ood_diagnosis"]["rescale_calibration"]["to_configs"] == "config/deployed_40m_incloud"
    # merged with the script defaults, the generated case configs replace the default labels
    C = R.F.deep_merge(R.DEFAULTS, rel)
    assert "incloud" in C["clouds"]["case_configs"]["single_cal_truthmask"]
    # idempotent: second run rewrites nothing, mtimes unchanged
    p = mimo / "config/deployed_40m_incloud/config_nadir_mimo_evaluate.yaml"
    t0 = p.stat().st_mtime_ns
    time.sleep(0.01)
    assert _run_mk(monkeypatch, mimo, rec) == 0
    out = capsys.readouterr().out
    assert "[write]" not in out and p.stat().st_mtime_ns == t0


def test_make_incloud_configs_nothing(tmp_path, monkeypatch, capsys):
    (tmp_path / "emulator" / "mimo").mkdir(parents=True)
    assert _run_mk(monkeypatch, tmp_path / "emulator" / "mimo", tmp_path / "reconstruction") == 0
    assert "nothing else written" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
def test_calib_ratios_and_rescale_bundle():
    old = {"angles": {"+0.0": {"t_scale": 2.0, "t_spread": 4.0}, "+26.1": {"t_scale": 1.0, "t_spread": 1.0}}}
    new = {"angles": {"+0.0": {"t_scale": 3.0, "t_spread": 2.0}, "+26.1": {"t_scale": 0.5, "t_spread": 1.5}}}
    r = R.calib_ratios(old, new)
    assert r["+0.0"] == {"ale_std": 1.5, "epi_std": 0.5} and r["+26.1"] == {"ale_std": 0.5, "epi_std": 1.5}
    B = {"target__ale_std_v+0.0": np.ones(3), "target__epi_std_v+0.0": np.ones(3) * 2,
         "target__abs_err_v+0.0": np.ones(3) * 7, "view__bott": np.zeros((3, 2))}
    B2 = R.rescale_bundle(B, r)
    assert np.allclose(B2["target__ale_std_v+0.0"], 1.5) and np.allclose(B2["target__epi_std_v+0.0"], 1.0)
    assert np.allclose(B2["target__abs_err_v+0.0"], 7) and np.allclose(B["target__ale_std_v+0.0"], 1)   # copy


def test_rescale_matches_reexport():
    """Rescaling targets exported with the old factors equals exporting with the new ones."""
    from emulator.mimo.pyct.mimo_inference import apply_calibration
    rng = np.random.default_rng(3)
    loc, scale = rng.normal(5, 1, (50, 1, 4)), rng.uniform(0.2, 1, (50, 1, 4))
    old = {"angles": {"+0.0": {"t_scale": 2.0, "t_spread": 3.0}}}
    new = {"angles": {"+0.0": {"t_scale": 0.7, "t_spread": 1.2}}}

    def targets(c):
        L, S = apply_calibration(loc, scale, [0.0], c)
        return {"target__ale_std_v+0.0": np.sqrt((2 * S[:, 0] ** 2).mean(-1)),
                "target__epi_std_v+0.0": np.sqrt(L[:, 0].var(-1, ddof=1)),
                "target__abs_err_v+0.0": np.abs(L[:, 0].mean(-1) - 5)}
    got, want = R.rescale_bundle(targets(old), R.calib_ratios(old, new)), targets(new)
    for k in want:
        assert np.allclose(got[k], want[k])


def test_ood_rescalers_skip_missing(tmp_path, monkeypatch):
    mimo, rec = _tree(tmp_path)
    _run_mk(monkeypatch, mimo, rec)
    monkeypatch.chdir(mimo)
    (tmp_path / "models/n705/calibration_incloud.json").write_text(json.dumps(
        {"angles": {"+0.0": {"t_scale": 1.0, "t_spread": 2.0}}}))
    P = {"rescale_calibration": {"from_configs": "config/deployed_40m", "to_configs": "config/deployed_40m_incloud"}}
    out = R._ood_rescalers(P, ["n705_cal", "nadir", "absent"])
    assert set(out) == {"n705_cal"} and out["n705_cal"]["+0.0"] == {"ale_std": 0.5, "epi_std": 0.5}
    assert R._ood_rescalers({}, ["n705"]) is None


def test_release_case_dir(tmp_path):
    C = {"release_case_dir": "release_incloud"}
    assert R._release_case_yaml(C, "single_cal_truthmask", 52).endswith(
        os.path.join("config", "release_incloud", "case_single_cal_truthmask_cloud052.yaml"))
    assert os.path.join("config", "release", "case_x_cloud001") in R._release_case_yaml({}, "x", 1)


# --------------------------------------------------------------------------- #
def _t1(root, run, shift=0.0):
    rows = []
    for d in ("baseline_10.5h", "test_30h", "AOD0_WIND05"):
        for v in ((-26.1, 0.0, 26.1) if run.startswith("single") else (-26.1, 0.0, 26.1)):
            for sub in ("all", "cloudy"):
                rows.append({"dataset": d, "group": "ID", "vza": v, "subset": sub, "N": 100, "RMSE": 2 + abs(v) / 10,
                             "bias": 0.1, "cov50": 0.45 + shift, "cov80": 0.7 + shift, "cov90": 0.8 + shift,
                             "cov95": 0.85 + shift, "ECE": 0.05, "NLL": 1.0, "CRPS": 1.2, "width80": 3.0,
                             "std_tot": 1.0, "epi_frac": 0.2})
    os.makedirs(os.path.join(root, run, "tables"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(root, run, "tables", "T1_overall.csv"), index=False)


def _release(d, shift=0.0):
    os.makedirs(d, exist_ok=True)
    rows = []
    for v, _ in FG.VAR3D:
        for c in (54, 52, 57):
            for dom in ("union", "truth support"):
                rows.append({"variant": v, "domain": dom, "held_out_cloud": c, "cov80_gauss_before": 0.5 + shift,
                             "cov80_after": 0.8, "CRPS_after": 20.0, "CRPS_gauss_before": 22.0})
    L = pd.DataFrame(rows)
    L.to_csv(os.path.join(d, "R3_3d_loco.csv"), index=False)
    s = L.groupby(["variant", "domain"]).agg(n_clouds=("held_out_cloud", "nunique"),
                                             cov80_gauss_before_mean=("cov80_gauss_before", "mean"),
                                             cov80_after_mean=("cov80_after", "mean")).reset_index()
    s.to_csv(os.path.join(d, "R3_3d_loco_summary.csv"), index=False)
    pd.DataFrame({"dataset": ["AOD0_WIND05", "SZA20", "test_30h"], "epi_ratio": [1.1, 1.0, 2.5 + shift],
                  "auroc_feature": [0.9, 0.6, 0.99], "auroc_epi": [0.6, 0.5, 0.8], "err_auroc_feature": [0.7, 0.6, 0.8],
                  "err_auroc_epi": [0.7, 0.6, 0.9], "err_auroc_tot": [0.7, 0.6, 0.9]}).to_csv(
        os.path.join(d, "R4_ood_diagnosis_summary.csv"), index=False)


def test_fig_and_compare_smoke(tmp_path):
    for r in ("single_cal", "multi_cal"):
        _t1(tmp_path / "incl_true", r, 0.1)
        _t1(tmp_path / "incl", r, 0.1)
        _t1(tmp_path / "union", r)
        _t1(tmp_path / "union_true", r, -0.1)
    for r in ("single_raw", "multi_raw"):
        _t1(tmp_path / "union", r, 0.2)
        _t1(tmp_path / "union_true", r, 0.2)
    _release(tmp_path / "rel_incl", 0.2)
    _release(tmp_path / "rel_union")
    for sub, ts in (("rec_union", 0.5), ("rec_incl", 1.0)):
        os.makedirs(tmp_path / sub)
        pd.DataFrame({"group": ["single"] * 2, "network": ["nadir", "n705"], "vza": [0.0, -70.5], "t_scale": [ts, ts],
                      "t_spread": [1.0, 2.0], "N_fit": [10, 10]}).to_csv(tmp_path / sub / "T_recal_params.csv", index=False)
    out = tmp_path / "figs"
    assert FG.main(["--uq-root", str(tmp_path / "incl_true"), "--raw-root", str(tmp_path / "union_true"),
                    "--compare-dir", str(tmp_path / "absent"), "--release-dir", str(tmp_path / "rel_incl"),
                    "--case-dir", str(tmp_path / "nocase"), "--out", str(out)]) == 0
    for f in ("uq_per_angle_skill.png", "uq_coverage_calibration.png", "uq_loco_3d_calibration.png", "uq_ood_detection.png"):
        assert (out / f).stat().st_size > 10_000, f
    assert not (out / "uq_3d_propagation.png").exists()                                  # case figures missing: skipped
    J = json.loads((out / "figdata.json").read_text())
    assert J["coverage"]["panels"][0]["series"]["Single-angle MIMO (cal.)"][1] == pytest.approx(0.8)
    assert J["loco"]["clouds"][0] == "54"
    cmp_out = tmp_path / "cmp"
    assert CR.main(["--out", str(cmp_out), "--recal-union", str(tmp_path / "rec_union"),
                    "--recal-incloud", str(tmp_path / "rec_incl"), "--uq-union", str(tmp_path / "union"),
                    "--uq-union-true", str(tmp_path / "union_true"), "--uq-incloud", str(tmp_path / "incl"),
                    "--uq-incloud-true", str(tmp_path / "incl_true"), "--release-union", str(tmp_path / "rel_union"),
                    "--release-incloud", str(tmp_path / "rel_incl"), "--case-root", str(tmp_path / "nocase")]) == 0
    P1 = pd.read_csv(cmp_out / "P1_params.csv")
    assert np.allclose(P1.t_scale_ratio, 2.0)
    W = pd.read_csv(cmp_out / "P2_pixel_metrics_wide.csv")
    w = W[(W.analysis_mask == "true") & (W.dataset == "test_30h") & (W.run == "single_cal")].iloc[0]
    assert w.cov80_incloud == pytest.approx(0.8) and w.cov80_union == pytest.approx(0.6)
    assert W[W.run == "single_raw"].cov80_none.notna().all()
    assert (cmp_out / "RECAL_COMPARISON.md").read_text().count("|") > 20
    assert not (cmp_out / "P5_case3d.csv").exists()
