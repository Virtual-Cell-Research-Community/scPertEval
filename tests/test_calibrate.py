"""Calibration mode: DRF/BDS over built-in positive/negative controls."""

from __future__ import annotations

import numpy as np

from scperteval.calibrators import CALIBRATORS
from scperteval.cli import _concrete
from scperteval.context import Context
from scperteval.dataset import Dataset
from scperteval.protocols.table import PROTOCOLS
from scperteval.runner import run_protocol
from scperteval.types import MetricOutcome, Protocol


def _run(name, calibrator, dataset_adata, cfg):
    ctx = Context(Dataset(dataset_adata, cfg), cfg)
    return run_protocol(_concrete(PROTOCOLS[name]), ctx, CALIBRATORS[calibrator])


def test_calibrators_registered():
    assert {"drf", "bds", "score"} <= set(CALIBRATORS)
    # drf/bds need both controls; score needs only the prediction
    assert CALIBRATORS["drf"].requires == ("positive", "negative")
    assert CALIBRATORS["score"].requires == ("prediction",)


def test_drf_rows_have_control_columns(dataset_adata, cfg_factory):
    agg, rows, seconds = _run("pearson_ctrl", "drf", dataset_adata, cfg_factory())
    assert seconds >= 0.0
    assert len(rows) == 4  # one row per perturbation
    cols = set(rows[0])
    assert {"protocol", "perturbation", "raw_positive", "raw_negative", "drf"} <= cols
    assert {"mean", "median"} <= set(agg)


def test_drf_positive_for_real_signal(dataset_adata, cfg_factory):
    # the positive control (held-out replicate) should beat the uninformative baseline,
    # so mean DRF is clearly positive on a dataset with strong perturbation signal.
    for name in ("pearson_ctrl", "mse"):
        agg, _, _ = _run(name, "drf", dataset_adata, cfg_factory())
        assert agg["mean"] > 0.0, name


def test_bds_is_a_fraction(dataset_adata, cfg_factory):
    agg, rows, _ = _run("pearson_ctrl", "bds", dataset_adata, cfg_factory())
    assert 0.0 <= agg["bds"] <= 1.0
    assert all(r["bds"] in (0.0, 1.0) for r in rows)  # per-perturbation BDS is binary


def test_de_protocol_calibrates(dataset_adata, cfg_factory):
    # the de representation should produce a finite, well-defined auprc (distinct DE blocks)
    agg, _, _ = _run("de_auprc", "drf", dataset_adata, cfg_factory())
    assert np.isfinite(agg["mean"])


def test_undefined_raw_metric_is_not_counted_as_bds_loss(dataset_adata, cfg_factory):
    import warnings

    def undefined(gt, candidate, ctx):
        return MetricOutcome(float("nan"), "constant_ground_truth")

    protocol = Protocol("undefined", undefined, representation="centroid", better="higher", perfect=1.0)
    ctx = Context(Dataset(dataset_adata, cfg_factory()), cfg_factory())
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        bds_agg, bds_rows, _ = run_protocol(protocol, ctx, CALIBRATORS["bds"])
        drf_agg, drf_rows, _ = run_protocol(protocol, ctx, CALIBRATORS["drf"])
    assert np.isnan(bds_agg["bds"])
    assert all(np.isnan(row["bds"]) for row in bds_rows)
    assert {row["undefined_reason"] for row in bds_rows} == {"constant_ground_truth"}
    assert np.isnan(drf_agg["mean"]) and np.isnan(drf_agg["median"])
    assert all(np.isnan(row["drf"]) for row in drf_rows)
    assert {row["undefined_reason"] for row in drf_rows} == {"constant_ground_truth"}


def test_score_propagates_undefined_outcome_reason(dataset_adata, predictions_factory):
    import warnings

    import scperteval as sp

    def undefined(gt, candidate, ctx):
        return MetricOutcome(float("nan"), "constant_ground_truth")

    protocol = Protocol("undefined_score", undefined, representation="centroid")
    prepared = sp.prepare(dataset_adata, [protocol], subsample=400, seed=0, min_cells=10, workers=1)
    pred = predictions_factory(dataset_adata, kind="degraded")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = sp.score(prepared, protocol, pred)
    assert np.isnan(res.aggregate["mean"]) and np.isnan(res.aggregate["median"])
    assert set(res.per_perturbation["undefined_reason"]) == {"constant_ground_truth"}


def test_drf_clamps_unbiased_estimates_beyond_perfect_without_censoring():
    lower = Protocol("ustat", lambda *_: 0.0, representation="population", better="lower", perfect=0.0)
    higher = Protocol("bounded", lambda *_: 0.0, representation="centroid", better="higher", perfect=1.0)

    # Both controls slightly below 0 (null unbiased U-statistic draw) -> clamped to 0, DRF = 0.0 (not NaN)
    both_neg = CALIBRATORS["drf"].per_pert({"positive": -0.002, "negative": -0.004}, lower)
    assert both_neg.value == 0.0
    assert both_neg.undefined_reason is None

    # Continuity across neg = 0 when positive loses (pos > 0 >= neg): stays -1.0 instead of jumping to NaN
    just_above = CALIBRATORS["drf"].per_pert({"positive": 0.05, "negative": 1e-8}, lower)
    just_below = CALIBRATORS["drf"].per_pert({"positive": 0.05, "negative": -1e-8}, lower)
    assert just_above.value == -1.0
    assert just_below.value == -1.0

    # Symmetric behavior for higher-is-better protocols
    outcome_hi = CALIBRATORS["drf"].per_pert({"positive": 0.8, "negative": 1.1}, higher)
    assert outcome_hi.value == -1.0
    assert outcome_hi.undefined_reason is None


def test_drf_null_ustatistic_retains_all_perturbations_with_zero_median():
    protocol = Protocol("ustat", lambda *_: 0.0, representation="population", better="lower", perfect=0.0)
    rng = np.random.default_rng(42)
    values = np.asarray(
        [
            CALIBRATORS["drf"].per_pert({"positive": float(p), "negative": float(n)}, protocol).value
            for p, n in zip(rng.normal(0.0, 0.01, 400), rng.normal(0.0, 0.01, 400), strict=True)
        ]
    )
    assert np.isfinite(values).all()
    agg = CALIBRATORS["drf"].aggregate(values)
    assert agg["median"] == 0.0
    assert abs(agg["mean"]) < 0.08


# --- Ahlmann-Eltze et al. 2025: heg_space + l2 (const-ae's protocol, ported natively) ---


def test_heg_k_protocols_resolve_and_calibrate(dataset_adata, cfg_factory):
    for name in ("pearson_heg_k", "pearson_ctrl_heg_k", "l2_heg_k"):
        agg, rows, _ = _run(name, "drf", dataset_adata, cfg_factory())
        assert np.isfinite(agg["mean"]), name
        assert len(rows) == 4


# --- Miller et al. 2025 / Vollenweider & Bühlmann 2026: R2 and DE-weighted delta correlations ---


def test_miller_r2_and_weighted_protocols_resolve_and_calibrate(dataset_adata, cfg_factory):
    names = (
        "pearson_ctrl_top_k",
        "pearson_ctrl_degs_padj",
        "weighted_pearson_ctrl_exp2",
        "weighted_pearson_pert_exp2",
        "r2_ctrl",
        "r2_ctrl_top_k",
        "r2_ctrl_degs_padj",
        "weighted_r2_ctrl_exp2",
        "r2_pert",
        "r2_pert_top_k",
        "r2_pert_degs_padj",
        "weighted_r2_pert_exp2",
        "nir",
    )
    for name in names:
        agg, rows, _ = _run(name, "drf", dataset_adata, cfg_factory())
        assert np.isfinite(agg["mean"]), name
        assert len(rows) == 4, name


def test_pearson_pert_retains_weak_perturbations_with_zero_interpolated_delta():
    import warnings

    import anndata as ad

    from scperteval.types import RunConfig

    rng = np.random.default_rng(9)
    ctrl = rng.normal(loc=1.5, scale=0.3, size=(40, 20))
    # p_strong1 & p_strong2 have strong signal; p_weak1 & p_weak2 are identical to the pool mean so BH padj == 1 -> alpha == 0.
    p_s1 = rng.normal(loc=4.0, scale=0.3, size=(30, 20))
    p_s2 = -p_s1.copy()
    p_w1 = np.zeros((30, 20))
    p_w1[:15, 0] = 1e-4  # gt_half varies slightly so gt is non-constant; tech_dup is 0 == LOO pool mean -> padj == 1
    p_w2 = p_w1.copy()
    for arr in (ctrl, p_s1, p_s2, p_w1, p_w2):
        arr[:, -1] = 0.0  # one unexpressed gene (p = 1.0), as in sparse scRNA-seq
    adata = ad.AnnData(np.vstack([ctrl, p_s1, p_s2, p_w1, p_w2]))
    adata.obs["perturbation"] = ["control"] * 40 + ["p_s1"] * 30 + ["p_s2"] * 30 + ["p_w1"] * 30 + ["p_w2"] * 30

    cfg = RunConfig(dataset="-", protocols=[], subsample=400, seed=0, min_cells=10, workers=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        agg, rows, _ = _run("pearson_pert", "drf", adata, cfg)
    assert np.isfinite(agg["mean"])
    by_pert = {r["perturbation"]: r for r in rows}
    assert by_pert["p_w1"]["raw_positive"] == 0.0
    assert np.isfinite(by_pert["p_w1"]["drf"])


def test_rank_drf_uses_exact_mid_rank_for_global_mean(dataset_adata, cfg_factory):
    _, rows, _ = _run("rank", "drf", dataset_adata, cfg_factory())
    assert [r["raw_negative"] for r in rows] == [0.5] * len(rows)
