"""Pure-function tests for the new metric family: r2, l2, weighted_pearson, weighted_r2, nir."""

from __future__ import annotations

import numpy as np
import pytest

from scperteval.protocols import metrics as M


def test_r2_is_perfect_for_identical_profiles():
    gt = np.array([1.0, 2.0, 3.0, -1.0, 0.5])
    assert M.r2(gt, gt.copy(), None) == 1.0


class _WeightCtx:
    """Fake Context serving a fixed DE statistic, which is what mejia_weights turns into weights."""

    current_pert = "p"

    class cfg:
        truth = "truth"

    def __init__(self, statistic=None):
        self.statistic = np.ones(10) if statistic is None else np.asarray(statistic, dtype=float)

    def de(self, pert, truth, ref):
        return type("_DE", (), {"statistic": self.statistic})()


#: A constant DE statistic makes mejia_weights fall back to uniform weights.
_UniformWeightCtx = _WeightCtx


def test_weighted_pearson_matches_pearson_with_uniform_weights():
    rng = np.random.default_rng(0)
    gt, pred = rng.normal(size=10), rng.normal(size=10)
    assert M.weighted_pearson(gt, pred, _UniformWeightCtx(), exp=2.0) == pytest.approx(M.pearson(gt, pred, None))


def test_weighted_r2_matches_r2_with_uniform_weights():
    rng = np.random.default_rng(0)
    gt, pred = rng.normal(size=10), rng.normal(size=10)
    assert M.weighted_r2(gt, pred, _UniformWeightCtx(), exp=2.0) == pytest.approx(M.r2(gt, pred, None))


def test_nir_is_one_minus_transpose_rank():
    rng = np.random.default_rng(0)
    gt = [rng.normal(size=5) for _ in range(4)]
    pred = [rng.normal(size=5) for _ in range(4)]
    assert np.allclose(M.nir(gt, pred, None), 1.0 - M.rank_retrieval(gt, pred, None, transpose=True))


def test_rank_retrieval_scores_tied_constant_baseline_at_exact_mid_rank():
    rng = np.random.default_rng(12)
    gt = [rng.normal(loc=i, size=16) for i in range(33)]
    global_mean = np.mean(gt, axis=0)
    pred = [global_mean.copy() for _ in range(33)]
    ranks = M.rank_retrieval(gt, pred, None, transpose=False)
    np.testing.assert_allclose(ranks, 0.5)
    self_ranks = M.rank_retrieval(gt, [g.copy() for g in gt], None, transpose=False)
    np.testing.assert_allclose(self_ranks, 0.0)
    # Partial ties across row 0 and row 32 (straddling 32-row SIMD GEMM tiles) stay exact and order-invariant.
    partial_pred = [rng.normal(size=16) for _ in range(33)]
    partial_pred[32] = partial_pred[0].copy()
    perm = rng.permutation(33)
    base = M.rank_retrieval(gt, partial_pred, None, transpose=False)
    perm_scores = M.rank_retrieval([gt[i] for i in perm], [partial_pred[i] for i in perm], None, transpose=False)
    np.testing.assert_allclose(perm_scores, base[perm], atol=0)


def test_r2_penalises_scale_error_where_pearson_does_not():
    """The reason to use R² over Pearson: correlation cannot see magnitude."""
    gt = np.array([2.0, 4.0, 6.0, 8.0])
    scaled = 3 * gt - 10  # perfectly correlated, badly off-scale
    assert M.pearson(gt, scaled, None) == pytest.approx(1.0)
    # SS_res = 80, SS_tot = 20 -> 1 - 80/20
    assert M.r2(gt, scaled, None) == pytest.approx(-3.0)


def test_r2_is_unbounded_below():
    """Mejia's Appendix B property: how far below 0 says how badly a prediction failed.

    Flooring would collapse these to one value, and with both controls floored the DRF
    numerator would go to 0 -- reporting a well-separated metric as uncalibrated.
    """
    gt = np.array([2.0, 4.0, 6.0, 8.0])
    assert M.r2(gt, 3 * gt - 10, None) < -1.0
    assert M.r2(gt, 10 * gt, None) < M.r2(gt, 3 * gt - 10, None)


def test_r2_is_zero_for_a_prediction_that_matches_the_mean():
    """A prediction carrying no perturbation-specific signal scores 0, not something flattering."""
    gt = np.array([2.0, 4.0, 6.0, 8.0])
    assert M.r2(gt, np.full_like(gt, gt.mean()), None) == pytest.approx(0.0)


def test_l2_is_zero_for_identical_profiles_and_matches_the_norm():
    gt = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.0, 2.0, 3.0, 8.0])
    assert M.l2(gt, gt.copy(), None) == 0.0
    assert M.l2(gt, pred, None) == pytest.approx(4.0)  # sqrt((8-4)^2)


def test_weighted_metrics_follow_the_weights():
    """The path that distinguishes them from their unweighted forms: non-uniform weights.

    Gene 0 is a far stronger DEG than the rest, so it dominates. A prediction wrong only on
    gene 0 must score worse than one wrong only on an unweighted gene.
    """
    ctx = _WeightCtx([10.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    gt = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    wrong_where_it_counts = gt.copy()
    wrong_where_it_counts[0] += 3.0
    wrong_elsewhere = gt.copy()
    wrong_elsewhere[3] += 3.0

    assert M.weighted_r2(gt, wrong_where_it_counts, ctx) < M.weighted_r2(gt, wrong_elsewhere, ctx)
    assert M.weighted_mse(gt, wrong_where_it_counts, ctx) > M.weighted_mse(gt, wrong_elsewhere, ctx)


def test_weighted_pearson_matches_an_independent_weighted_correlation():
    """Checked against the general form, which divides through by the weight sum."""
    from scperteval.blocks.de import mejia_weights

    rng = np.random.default_rng(3)
    stat = rng.normal(size=40)
    gt, pred = rng.normal(size=40), rng.normal(size=40)
    w = mejia_weights(stat, exp=2.0)

    wn = w / w.sum()
    mx, my = np.sum(wn * gt), np.sum(wn * pred)
    cov = np.sum(wn * (gt - mx) * (pred - my))
    expected = cov / np.sqrt(np.sum(wn * (gt - mx) ** 2) * np.sum(wn * (pred - my) ** 2))

    ctx = _WeightCtx(stat)
    assert M.weighted_pearson(gt, pred, ctx, exp=2.0) == pytest.approx(expected)


def test_weighted_metrics_return_nan_when_no_gene_carries_weight():
    """An all-non-finite DE statistic gives zero weights; there is nothing to correlate."""
    ctx = _WeightCtx(np.full(6, np.nan))
    gt, pred = np.arange(6.0), np.arange(6.0) + 1
    assert np.isnan(M.weighted_pearson(gt, pred, ctx))
    assert np.isnan(M.weighted_r2(gt, pred, ctx))


@pytest.mark.parametrize(
    ("metric", "perfect"),
    [
        (M.mae, 0.0),
        (M.spearman, 1.0),
        (M.cosine, 1.0),
        (M.squared_pearson, 1.0),
        (M.explained_variance, 1.0),
        (M.clipped_r2, 1.0),
    ],
)
def test_scalar_metrics_attain_perfect_self_score(metric, perfect):
    values = np.array([0.0, 2.0, -1.0, 4.0])
    assert metric(values, values, None) == pytest.approx(perfect)


def test_spearman_and_squared_pearson_constant_conventions():
    varying = np.array([0.0, 1.0, 2.0])
    constant = np.ones(3)
    singleton = np.array([1.0])
    ctx = _WeightCtx(np.array([2.0, 1.0, 3.0]))
    ctx_single = _WeightCtx(np.array([2.0]))
    for metric in (M.pearson, M.spearman, M.squared_pearson):
        assert metric(varying, constant, None) == 0.0
        assert np.isnan(metric(constant, varying, None))
        assert np.isnan(metric(singleton, singleton, None))
    assert M.weighted_pearson(varying, constant, ctx) == 0.0
    assert np.isnan(M.weighted_pearson(constant, varying, ctx))
    assert np.isnan(M.weighted_pearson(singleton, singleton, ctx_single))
    for metric in (M.r2, M.clipped_r2, M.explained_variance):
        assert np.isnan(metric(constant, varying, None))
        assert np.isnan(metric(constant, constant, None))
        assert np.isnan(metric(singleton, singleton, None))
    assert np.isnan(M.weighted_r2(constant, varying, ctx))
    assert np.isnan(M.weighted_r2(singleton, singleton, ctx_single))


def test_cosine_handles_constant_and_zero_vectors():
    varying = np.array([0.0, 1.0, 2.0])
    constant = np.ones(3)
    zeros = np.zeros(3)
    # Non-zero constant vectors have well-defined cosine similarity (1.0 with themselves)
    assert M.cosine(constant, constant, None) == pytest.approx(1.0)
    # Only the zero vector has undefined cosine similarity
    assert np.isnan(M.cosine(zeros, varying, None))
    assert M.cosine(varying, zeros, None) == 0.0


def test_scalar_metrics_on_non_identical_profiles():
    assert M.mae(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0]), None) == pytest.approx(2.0)
    assert M.spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 40.0, 30.0]), None) == pytest.approx(0.8)
    assert M.cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0]), None) == pytest.approx(0.0)
    assert M.cosine(np.array([1.0, 0.0]), np.array([-1.0, 0.0]), None) == pytest.approx(-1.0)
    gt = np.array([1.0, 2.0, 3.0, 4.0])
    assert M.squared_pearson(gt, -gt, None) == pytest.approx(1.0)
    gt_r2 = np.array([2.0, 4.0, 6.0, 8.0])
    assert M.clipped_r2(gt_r2, 3 * gt_r2 - 10, None) == pytest.approx(0.0)  # raw r2 is -3.0
    assert M.explained_variance(gt, gt + 10.0, None) == pytest.approx(1.0)  # invariant to constant shift


def test_unbiased_mmd_median_uses_candidate_independent_reference_bandwidth():
    """Bandwidth comes from ground truth X alone, so competing candidates share one RKHS kernel."""
    rng = np.random.default_rng(7)
    gt = rng.normal(loc=2.0, scale=0.5, size=(30, 8))
    pos = rng.normal(loc=2.0, scale=0.5, size=(30, 8))
    # Large sparse/zero-dominated negative pool (>75% zero rows) previously collapsed pooled
    # median sigma to 0.0 and awarded s_neg = 0.0 < s_pos, inverting DRF to -1.0.
    neg = np.zeros((400, 8))
    neg[:40] = rng.normal(loc=0.0, scale=0.5, size=(40, 8))

    s_pos = M.unbiased_mmd_median(gt, pos, None)
    s_neg = M.unbiased_mmd_median(gt, neg, None)
    assert s_neg > 0.2
    assert s_pos < s_neg

    # Adding far-away variance to a candidate must not shrink its MMD via bandwidth inflation.
    sq_xx = M._sq_dists(gt, gt)
    sigma_gt = float(np.median(np.sqrt(sq_xx[~np.eye(len(gt), dtype=bool)])))
    gamma = 1.0 / (2.0 * sigma_gt * sigma_gt)
    k_xx = np.exp(-gamma * sq_xx)
    k_yy = np.exp(-gamma * M._sq_dists(neg, neg))
    k_xy = np.exp(-gamma * M._sq_dists(gt, neg))
    expected_neg = (
        (k_xx.sum() - np.trace(k_xx)) / (len(gt) * (len(gt) - 1))
        + (k_yy.sum() - np.trace(k_yy)) / (len(neg) * (len(neg) - 1))
        - 2.0 * k_xy.mean()
    )
    assert s_neg == pytest.approx(expected_neg)


def test_unbiased_mmd_median_penalises_collapsed_distant_predictions():
    """Zero within-population spread must never return 0.0 when X and Y differ."""
    zeros = np.zeros((12, 4))
    near = np.full((12, 4), 0.5)
    far = np.full((12, 4), 3.0)

    assert M.unbiased_mmd_median(zeros, zeros.copy(), None) == pytest.approx(0.0)
    score_near = M.unbiased_mmd_median(zeros, near, None)
    score_far = M.unbiased_mmd_median(zeros, far, None)
    assert 0.0 < score_near < score_far

    # Sparse ground truth with >50% identical zero cells still extracts positive reference scale.
    sparse_gt = np.zeros((20, 4))
    sparse_gt[:5] = np.array(
        [[1.0, 2.0, 0.5, 1.5], [1.2, 1.8, 0.7, 1.3], [0.8, 2.2, 0.4, 1.7], [1.5, 1.5, 0.6, 1.1], [0.9, 2.1, 0.5, 1.6]]
    )
    collapsed_pred = np.full((80, 4), 5.0)
    assert M.unbiased_mmd_median(sparse_gt, collapsed_pred, None) > 0.5
