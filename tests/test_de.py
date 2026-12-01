"""Tests for the differential-expression backends, focused on the scanpy
``t-test_overestim_var`` variant added as a selectable DE method."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scanpy as sc

from scperteval.blocks.de import DE_METHODS, _moments, de_ttest_overestim, mejia_weights, ttest_from_moments


def _scanpy_overestim(Xt, Xr):
    """scanpy's own t-test_overestim_var scores/pvals for `target` vs `reference`,
    re-indexed back to gene order."""
    ng = Xt.shape[1]
    names = [str(i) for i in range(ng)]
    adata = ad.AnnData(np.vstack([Xt, Xr]).astype(np.float64))
    adata.var_names = names
    adata.obs["g"] = ["target"] * Xt.shape[0] + ["reference"] * Xr.shape[0]
    adata.obs["g"] = adata.obs["g"].astype("category")
    sc.tl.rank_genes_groups(adata, "g", groups=["target"], reference="reference", method="t-test_overestim_var")
    res = adata.uns["rank_genes_groups"]
    order = np.array([int(n) for n in res["names"]["target"]])
    scores = np.empty(ng)
    scores[order] = np.asarray(res["scores"]["target"], dtype=np.float64)
    pvals = np.empty(ng)
    pvals[order] = np.asarray(res["pvals"]["target"], dtype=np.float64)
    return scores, pvals


def test_overestim_var_matches_scanpy():
    """Our backend reproduces scanpy's t-test_overestim_var statistic and p-values."""
    rng = np.random.default_rng(0)
    Xt = rng.poisson(1.0, (40, 60)).astype(np.float64)  # small target group
    Xr = rng.poisson(1.3, (90, 60)).astype(np.float64)  # larger reference
    de = de_ttest_overestim(Xt, Xr)
    sc_scores, sc_pvals = _scanpy_overestim(Xt, Xr)
    assert np.allclose(de.statistic, sc_scores, atol=1e-5, rtol=1e-4)
    assert np.allclose(de.pvalue, sc_pvals, atol=1e-6, rtol=1e-4)
    assert de.pvalue_adj.shape == de.statistic.shape


def test_overestim_var_differs_from_plain_ttest():
    """Sanity: the overestimated-variance variant is more conservative (|t| no larger)."""
    rng = np.random.default_rng(1)
    Xt = rng.poisson(1.0, (30, 50)).astype(np.float64)
    Xr = rng.poisson(1.4, (120, 50)).astype(np.float64)
    over = de_ttest_overestim(Xt, Xr)
    plain = DE_METHODS["t-test"](Xt, Xr)
    assert np.all(np.abs(over.statistic) <= np.abs(plain.statistic) + 1e-9)
    assert not np.allclose(over.statistic, plain.statistic)


def test_overestim_var_registered_and_selectable():
    """It is a registered DE method, hence a selectable `run --de-method` backend
    (choices = DE_METHODS.names()) so new protocols can use it."""
    assert "t-test_overestim_var" in DE_METHODS
    assert "t-test_overestim_var" in DE_METHODS.names()


def test_mejia_weights_basic():
    """Min-max normalises |score|, raises to `exp`, and returns a per-gene distribution:
    the largest-magnitude gene carries the most weight, |score|=0 gets none, weights sum to 1."""
    w = mejia_weights(np.array([-4.0, 1.0, 0.0, 2.0]), exp=2.0)
    assert np.argmax(w) == 0  # |-4| is the max effect -> most weight
    assert w[2] == 0.0  # |0| is the min effect -> no weight
    assert np.all(w >= 0.0)
    assert w.sum() == 1.0
    # matches the closed-form: (minmax(|s|) ** exp) normalised to sum 1
    expected = np.array([1.0, 0.25, 0.0, 0.5]) ** 2.0
    assert np.allclose(w, expected / expected.sum())


def test_mejia_weights_exp_sharpens():
    """A larger exponent concentrates weight on the strongest-effect genes."""
    s = np.array([4.0, 2.0, 1.0])
    assert mejia_weights(s, exp=4.0)[0] > mejia_weights(s, exp=1.0)[0]


def test_mejia_weights_constant_score_is_uniform():
    """No spread to normalise against -> fall back to uniform weights (no NaN/inf)."""
    w = mejia_weights(np.full(5, 3.0))
    assert np.allclose(w, np.full(5, 1.0 / 5))
    assert w.sum() == 1.0


def test_mejia_weights_handles_nan():
    """NaN scores (e.g. a zero-variance gene's t-statistic) don't poison the min/max
    and come back as 0 weight, leaving a valid distribution over the finite genes."""
    w = mejia_weights(np.array([1.0, np.nan, 3.0, 2.0]))
    assert np.isfinite(w).all()
    assert w[1] == 0.0  # nan input -> 0 weight
    assert w.sum() == 1.0


def test_overestim_var_runs_through_export_path():
    """Hits the real export path used by `scperteval de`: compute_de_export -> ctx.de
    -> DE_METHODS dispatch, on a tiny in-memory dataset."""
    from scperteval.context import Context
    from scperteval.dataset import Dataset
    from scperteval.runner import compute_de
    from scperteval.types import RunConfig

    rng = np.random.default_rng(2)
    ng = 40
    parts, labels = [], []
    for lab, mean, n in [("control", 1.0, 80), ("pertA", 1.6, 50), ("pertB", 0.7, 50)]:
        parts.append(rng.poisson(mean, (n, ng)))
        labels += [lab] * n
    adata = ad.AnnData(np.vstack(parts).astype(np.float64))
    adata.var_names = [f"g{i}" for i in range(ng)]
    adata.obs["perturbation"] = labels
    cfg = RunConfig(
        dataset="-", protocols=[], de_method="t-test_overestim_var", subsample=200, seed=0, min_cells=10, workers=1
    )
    ctx = Context(Dataset(adata, cfg), cfg)
    ctx._ensure_reference_sums()
    stat, padj = compute_de(ctx)
    assert stat.shape == (len(ctx.perturbations), ng)
    assert padj.shape == stat.shape
    assert np.isfinite(stat).all()


def test_ttest_declares_moment_capability():
    """t-test carries its moment implementation as a registry capability (not a name special-case);
    a cells-only method like MWU does not."""
    assert DE_METHODS.meta("t-test").get("from_moments") is ttest_from_moments
    assert DE_METHODS.meta("MWU").get("from_moments") is None


def test_moment_capability_dispatches_through_cache():
    """A registered moment-based method routes through Context's shared moment cache — its
    `from_moments` is called, the cells path is not, and a source's moments are computed once
    and reused across perturbations (no per-comparison recompute)."""
    from scperteval.context import Context
    from scperteval.dataset import Dataset
    from scperteval.types import RunConfig

    calls = {"from_moments": 0, "cells": 0}

    def spy_from_moments(*moments):
        calls["from_moments"] += 1
        return ttest_from_moments(*moments)

    @DE_METHODS.register("spy_moment", description="test double", from_moments=spy_from_moments)
    def de_spy(target, reference):
        calls["cells"] += 1
        return spy_from_moments(*_moments(target), *_moments(reference))

    try:
        rng = np.random.default_rng(3)
        ng = 30
        parts, labels = [], []
        for lab, mean, n in [("control", 1.0, 60), ("pertA", 1.5, 40), ("pertB", 0.8, 40)]:
            parts.append(rng.poisson(mean, (n, ng)))
            labels += [lab] * n
        adata = ad.AnnData(np.vstack(parts).astype(np.float64))
        adata.var_names = [f"g{i}" for i in range(ng)]
        adata.obs["perturbation"] = labels
        cfg = RunConfig(
            dataset="-", protocols=[], de_method="spy_moment", subsample=200, seed=0, min_cells=10, workers=1
        )
        ctx = Context(Dataset(adata, cfg), cfg)

        perts = ctx.perturbations
        results = [ctx.de(p, "control", "all_perturbed") for p in perts]

        # The moment capability was used for every comparison; the cells path never was.
        assert calls["from_moments"] == len(perts)
        assert calls["cells"] == 0
        # The `control` source's moments were computed once and reused across perturbations.
        assert [k[1] for k in ctx._store.memo if k[0] == "moments"] == ["control"]
        # And it agrees with computing t-test directly from the same cached moments.
        for p, de in zip(perts, results, strict=True):
            expected = ttest_from_moments(*ctx._moments("control", p), *ctx._moments("all_perturbed", p))
            assert np.allclose(de.statistic, expected.statistic, equal_nan=True)
            assert np.allclose(de.effect_size, expected.effect_size, equal_nan=True)
    finally:
        DE_METHODS._items.pop("spy_moment", None)


def test_moments_and_ttest_float32_constant_columns_no_cancellation():
    """Constant non-zero float32/float64 columns (dense and sparse) must produce exact 0.0 variance
    and deterministic t=0, p=1 against zero or identical-constant references — never IEEE-754 ULP roulette."""
    import scipy.sparse as sp

    rng = np.random.default_rng(42)
    vals = np.concatenate(
        [
            np.array([0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0, 1.2345, 3.14159], dtype=np.float32),
            rng.uniform(1e-5, 10.0, size=100).astype(np.float32),
        ]
    )
    Xt32 = np.broadcast_to(vals, (53, len(vals))).copy()
    Xr32_zero = np.zeros((107, len(vals)), dtype=np.float32)
    Xr32_same = np.broadcast_to(vals, (107, len(vals))).copy()
    Xt64 = Xt32.astype(np.float64)
    Xr64_zero = Xr32_zero.astype(np.float64)
    Xr64_same = Xr32_same.astype(np.float64)

    for Xt in (Xt32, Xt64, sp.csr_matrix(Xt32), sp.csr_matrix(Xt64), sp.csc_matrix(Xt32)):
        m, v, n = _moments(Xt)
        assert m.dtype == np.float64
        assert v.dtype == np.float64
        assert n == 53
        np.testing.assert_array_equal(m, vals.astype(np.float64))
        np.testing.assert_array_equal(v, np.zeros_like(m))

        for Xr in (Xr32_zero, Xr64_zero, sp.csr_matrix(Xr32_zero), Xr32_same, Xr64_same, sp.csr_matrix(Xr32_same)):
            res = DE_METHODS["t-test"](Xt, Xr)
            over = de_ttest_overestim(Xt, Xr)
            for out in (res, over):
                np.testing.assert_array_equal(out.statistic, np.zeros(len(vals)))
                np.testing.assert_array_equal(out.pvalue, np.ones(len(vals)))
                np.testing.assert_array_equal(out.pvalue_adj, np.ones(len(vals)))


def test_moments_sparse_dense_and_scipy_equivalence():
    """Two-pass float64 _moments and de_ttest agree across dense/sparse float32 & float64,
    shifted high-offset distributions, uncanonical duplicate CSRs, and scipy.stats.ttest_ind."""
    import scipy.sparse as sp
    from scipy import stats

    rng = np.random.default_rng(11)
    # Mix sparse log1p-Poisson expression in float32 with zero-variance background genes.
    Xt32 = np.zeros((60, 80), dtype=np.float32)
    Xr32 = np.zeros((90, 80), dtype=np.float32)
    Xt32[:, :60] = np.log1p(rng.poisson(1.2, size=(60, 60))).astype(np.float32)
    Xr32[:, :60] = np.log1p(rng.poisson(0.8, size=(90, 60))).astype(np.float32)
    Xt32[:, 60:70] = rng.uniform(1e-4, 0.05, size=10).astype(np.float32)  # constant lifted leakage vs 0 ref

    Xt64, Xr64 = Xt32.astype(np.float64), Xr32.astype(np.float64)
    ref_scipy = stats.ttest_ind(Xt64[:, :60], Xr64[:, :60], axis=0, equal_var=False)

    base = DE_METHODS["t-test"](Xt64, Xr64)
    np.testing.assert_allclose(base.statistic[:60], ref_scipy.statistic, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(base.pvalue[:60], ref_scipy.pvalue, rtol=1e-11, atol=1e-15)
    np.testing.assert_array_equal(base.statistic[60:], 0.0)
    np.testing.assert_array_equal(base.pvalue[60:], 1.0)

    for Xt in (Xt32, sp.csr_matrix(Xt32), sp.csc_matrix(Xt32), sp.coo_matrix(Xt32), sp.csr_array(Xt64)):
        for Xr in (Xr32, sp.csr_matrix(Xr32), sp.csc_matrix(Xr64)):
            got = DE_METHODS["t-test"](Xt, Xr)
            np.testing.assert_allclose(got.statistic, base.statistic, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(got.pvalue, base.pvalue, rtol=1e-12, atol=1e-15)

    # Large-offset shifted float64 columns where one-pass E[X^2] - E[X]^2 loses all precision:
    Xs_t = 1e6 + 1e-3 * rng.standard_normal((50, 20))
    Xs_r = 1e6 + 5e-4 + 1e-3 * rng.standard_normal((70, 20))
    expected_s = stats.ttest_ind(Xs_t, Xs_r, axis=0, equal_var=False)
    for wrapper in (np.asarray, sp.csr_matrix):
        got_s = DE_METHODS["t-test"](wrapper(Xs_t), wrapper(Xs_r))
        np.testing.assert_allclose(got_s.statistic, expected_s.statistic, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(got_s.pvalue, expected_s.pvalue, rtol=1e-8, atol=1e-15)

    # Uncanonical CSR with duplicate coordinates and explicit stored zeros:
    Xd = np.array([[0.0, 0.375, 1.5], [0.0, 0.375, 0.0], [0.0, 0.375, 3.0]], dtype=np.float64)
    X_dup = sp.csr_matrix(
        (
            np.array([0.125, 0.25, 1.5, 0.0, 0.0, 0.375, 0.375, 3.0]),
            np.array([1, 1, 2, 0, 0, 1, 1, 2]),
            np.array([0, 4, 6, 8]),
        ),
        shape=(3, 3),
    )
    X_dup.has_canonical_format = False
    md, vd, nd = _moments(Xd)
    ms, vs, ns = _moments(X_dup)
    assert nd == ns == 3
    np.testing.assert_allclose(ms, md, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(vs, vd, rtol=1e-15, atol=0.0)
    assert vs[0] == 0.0 and vs[1] == 0.0

    # Degenerate n=0 and n=1 cell counts + tiny non-zero variance (no se2**2 underflow in df):
    m0, v0, n0 = _moments(np.empty((0, 4), dtype=np.float32))
    assert n0 == 0 and np.isnan(m0).all() and np.isnan(v0).all()
    m1, v1, n1 = _moments(sp.csr_matrix(np.array([[0.0, 2.5]], dtype=np.float32)))
    assert n1 == 1 and np.array_equal(m1, [0.0, 2.5]) and np.array_equal(v1, [0.0, 0.0])
    tiny = ttest_from_moments(
        np.array([2e-100], dtype=np.float64),
        np.array([1e-200], dtype=np.float64),
        50,
        np.array([0.0], dtype=np.float64),
        np.array([1e-200], dtype=np.float64),
        50,
    )
    expected_df = 98.0
    expected_t = 2e-100 / np.sqrt(2e-200 / 50)
    np.testing.assert_allclose(tiny.statistic, [expected_t], rtol=1e-13)
    np.testing.assert_allclose(tiny.pvalue, [2.0 * stats.t.sf(expected_t, expected_df)], rtol=1e-12)


def test_context_leave_one_out_reference_moments_avoid_cancellation():
    """Cached leave-one-out reference moments match direct two-pass _moments on constant and
    perturbation-exclusive columns without E[X^2] - E[X]^2 cancellation."""
    from scperteval.context import Context
    from scperteval.dataset import Dataset
    from scperteval.types import RunConfig

    rng = np.random.default_rng(19)
    const_vals = rng.uniform(0.01, 5.0, size=40)
    ctrl = np.zeros((60, 120), dtype=np.float64)
    # Cols 0..39: globally constant across pertA & pertB
    # Cols 40..79: active in pertA, constant non-zero in pertB
    # Cols 80..119: active in pertA, silent (0.0) in pertB
    pertA = np.hstack(
        [
            np.broadcast_to(const_vals, (50, 40)).copy(),
            rng.uniform(1.0, 8.0, size=(50, 40)),
            rng.uniform(1.0, 8.0, size=(50, 40)),
        ]
    )
    pertB = np.hstack(
        [
            np.broadcast_to(const_vals, (150, 40)).copy(),
            np.broadcast_to(const_vals, (150, 40)).copy(),
            np.zeros((150, 40), dtype=np.float64),
        ]
    )
    X = np.vstack([ctrl, pertA, pertB])
    labels = np.array(["control"] * 60 + ["pertA"] * 50 + ["pertB"] * 150)
    perm = rng.permutation(len(X))
    adata = ad.AnnData(X[perm])
    adata.var_names = [f"g{i}" for i in range(120)]
    adata.obs["perturbation"] = labels[perm]

    cfg = RunConfig(dataset="-", protocols=[], de_method="t-test", subsample=500, seed=0, min_cells=10, workers=1)
    ctx = Context(Dataset(adata, cfg), cfg)
    mr, vr, kr = ctx._moments("all_perturbed", "pertA")
    md, vd, kd = _moments(ctx.reference().subset("pertA"))
    assert kr == kd == 150
    np.testing.assert_array_equal(vr, np.zeros(120))
    np.testing.assert_array_equal(vr, vd)
    np.testing.assert_array_equal(mr, md)

    # Comparing constant control (all 0) against constant LOO reference must produce t=0, p=1 everywhere.
    de = ctx.de("pertA", "control", "all_perturbed")
    np.testing.assert_array_equal(de.statistic, np.zeros(120))
    np.testing.assert_array_equal(de.pvalue, np.ones(120))


def test_builtin_and_custom_de_methods_populate_mean_difference_effect_size():
    """Every DE backend records ``effect_size = mean_target - mean_reference`` alongside ``statistic``."""
    from scperteval.blocks.de import bh
    from scperteval.context import Context
    from scperteval.dataset import Dataset
    from scperteval.types import PerturbationDEResult, RunConfig

    rng = np.random.default_rng(5)
    Xt = rng.normal(loc=2.5, scale=0.8, size=(40, 12))
    Xr = rng.normal(loc=1.0, scale=0.5, size=(60, 12))
    expected_effect = Xt.mean(0) - Xr.mean(0)

    for name in ("t-test", "t-test_overestim_var", "MWU"):
        res = DE_METHODS[name](Xt, Xr)
        assert res.effect_size is not None
        assert np.allclose(res.effect_size, expected_effect)
        assert not np.allclose(res.effect_size, res.statistic)

    @DE_METHODS.register("custom_no_effect", description="omits effect_size")
    def _custom(target, reference):
        stat = np.ones(target.shape[1])
        pval = np.full(target.shape[1], 0.5)
        return PerturbationDEResult(statistic=stat, pvalue=pval, pvalue_adj=bh(pval))

    try:
        adata = ad.AnnData(np.vstack([Xr, Xt]).astype(np.float64))
        adata.var_names = [f"g{i}" for i in range(12)]
        adata.obs["perturbation"] = ["control"] * len(Xr) + ["pertA"] * len(Xt)
        cfg = RunConfig(dataset="-", protocols=[], de_method="custom_no_effect", subsample=200, seed=0, min_cells=10)
        ctx = Context(Dataset(adata, cfg), cfg)
        res = ctx.de("pertA", "gt_all_cells", "control")
        assert res.effect_size is not None
        assert np.allclose(res.effect_size, expected_effect)
    finally:
        DE_METHODS._items.pop("custom_no_effect", None)
