"""Tests for symmetric DE views, DE gene-universe restriction via Protocol.space, and pure DE metrics."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
from conftest import make_dataset

import scperteval as sp
from scperteval.blocks import spaces
from scperteval.protocols import metrics as M
from scperteval.types import MetricOutcome, PerturbationDEResult, Protocol


def _de(stat, padj):
    stat = np.asarray(stat, dtype=float)
    padj = np.asarray(padj, dtype=float)
    return PerturbationDEResult(stat, padj, padj)


@pytest.mark.parametrize(
    "metric",
    [
        M.de_auprc,
        M.de_auroc,
        partial(M.de_overlap, k=2),
        M.de_overlap_at_truth_size,
        M.de_direction_concordance,
        M.de_spearman,
        partial(M.de_spearman, degs_only=True),
        M.de_recall,
        M.de_precision,
        M.de_f1,
        M.de_macro_f1,
        M.de_jaccard,
    ],
)
def test_de_metrics_attain_perfect_score_on_identical_results(metric):
    result = _de([4.0, -3.0, 0.2, -0.1], [0.001, 0.01, 0.8, 0.9])
    got = metric(result, result, None)
    assert isinstance(got, float)
    assert got == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metric",
    [
        M.de_auprc,
        M.de_overlap_at_truth_size,
        M.de_direction_concordance,
        M.de_recall,
        M.de_precision,
        M.de_f1,
        M.de_macro_f1,
        M.de_jaccard,
    ],
)
def test_de_metrics_are_undefined_when_truth_has_no_positive_degs(metric):
    result = _de([0.2, -0.1, 0.3, -0.4], [0.8, 0.9, 0.7, 0.6])
    outcome = metric(result, result, None)
    assert isinstance(outcome, MetricOutcome)
    assert np.isnan(outcome.value)
    assert outcome.undefined_reason == "no_ground_truth_positive_degs"


def test_de_auroc_reports_single_ground_truth_class():
    all_neg = _de([0.2, -0.1, 0.3, -0.4], [0.8, 0.9, 0.7, 0.6])
    all_pos = _de([4.0, -3.0, 5.0, -2.0], [0.001, 0.002, 0.001, 0.01])
    for res in (all_neg, all_pos):
        outcome = M.de_auroc(res, res, None)
        assert isinstance(outcome, MetricOutcome)
        assert outcome.undefined_reason == "single_ground_truth_class"
    # Degenerate all-positive universes must never silently score 1.0 on ranking/macro metrics.
    for metric in (M.de_auprc, M.de_macro_f1, M.de_overlap_at_truth_size):
        outcome = metric(all_pos, all_pos, None)
        assert isinstance(outcome, MetricOutcome)
        assert np.isnan(outcome.value)
        assert outcome.undefined_reason == "single_ground_truth_class"


def test_de_spearman_reports_constant_ground_truth_and_handles_constant_prediction():
    varying = _de([4.0, -3.0, 0.2, -0.1], [0.001, 0.01, 0.8, 0.9])
    constant = _de([1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5])
    out = M.de_spearman(constant, varying, None)
    assert isinstance(out, MetricOutcome)
    assert out.undefined_reason == "constant_ground_truth_de_statistic"
    assert M.de_spearman(varying, constant, None) == 0.0


def test_de_direction_concordance_uses_signed_statistics():
    truth = _de([4.0, -3.0, 0.2, -0.1], [0.001, 0.01, 0.8, 0.9])
    flipped = _de([-4.0, 3.0, 0.2, -0.1], [0.001, 0.01, 0.8, 0.9])
    partial_match = _de([4.0, 3.0, -9.0, 9.0], [0.001, 0.01, 0.001, 0.001])
    assert M.de_direction_concordance(truth, flipped, None) == pytest.approx(0.0)
    assert M.de_direction_concordance(truth, partial_match, None) == pytest.approx(0.5)


def test_de_set_and_ranking_metrics_on_partial_match():
    # Truth DEGs: {g0, g1}; Predicted DEGs: {g0, g2}.
    # TP=1, FP=1, FN=1, TN=1 -> precision=0.5, recall=0.5, f1=0.5, macro_f1=0.5, jaccard=1/3.
    truth = _de([5.0, -4.0, 0.2, -0.1], [0.001, 0.01, 0.8, 0.9])
    pred = _de([5.0, 0.3, -4.0, -0.1], [0.001, 0.6, 0.01, 0.9])
    assert M.de_precision(truth, pred, None) == pytest.approx(0.5)
    assert M.de_recall(truth, pred, None) == pytest.approx(0.5)
    assert M.de_f1(truth, pred, None) == pytest.approx(0.5)
    assert M.de_macro_f1(truth, pred, None) == pytest.approx(0.5)
    assert M.de_jaccard(truth, pred, None) == pytest.approx(1.0 / 3.0)
    assert M.de_overlap_at_truth_size(truth, pred, None) == pytest.approx(0.5)
    # With top_k=1 ranked by significance, truth positive is {g0} and pred's top-1 is {g0} -> perfect.
    assert M.de_auprc(truth, pred, None, top_k=1, rank_by="significance") == pytest.approx(1.0)
    assert M.de_auroc(truth, pred, None, top_k=1, rank_by="significance") == pytest.approx(1.0)


def test_force_include_and_exclude_target_preserve_biological_de_labels():
    from scperteval.context import Context
    from scperteval.dataset import Dataset
    from scperteval.types import RunConfig

    adata = make_dataset()
    adata.var_names = ["pertA", "g1", "g2", "g3", *[f"g{i}" for i in range(4, 60)]]
    cfg = RunConfig(dataset="-", protocols=[], subsample=400, seed=0, min_cells=10, workers=1, truth="gt_all_cells")
    ctx = Context(Dataset(adata, cfg), cfg)

    # Target gene (index 0 = "pertA") is NOT DE (padj=0.8); pick one non-target HVG as the true DEG.
    hvg5 = spaces.hvg(5).select(ctx, None)
    deg_idx = next(int(i) for i in hvg5 if i != 0)
    t_stat = np.zeros(60, dtype=float)
    t_padj = np.full(60, 0.9, dtype=float)
    t_stat[0], t_padj[0] = 8.0, 0.8
    t_stat[deg_idx], t_padj[deg_idx] = 4.0, 0.001
    p_stat = t_stat.copy()
    p_padj = t_padj.copy()
    p_stat[0], p_padj[0] = -8.0, 0.001  # opposite sign on non-DE target!

    truth_de = _de(t_stat, t_padj)
    pred_de = _de(p_stat, p_padj)
    ctx.de = lambda pert, source, reference="control": truth_de if source == "gt_all_cells" else pred_de  # type: ignore[method-assign]

    # Force-including pertA in the universe must NOT make it a positive DEG; only deg_idx is scored -> 1.0.
    include_proto = Protocol(
        "de_dir_inc", M.de_direction_concordance, "de", space=spaces.hvg(5) | spaces.own_target(), reference="control"
    )
    gt_view = ctx.view("pertA", "gt_all_cells", include_proto)
    pred_view = ctx.view("pertA", "prediction", include_proto)
    assert M.de_direction_concordance(gt_view, pred_view, ctx) == pytest.approx(1.0)

    # Excluding pertA removes it from the DE universe cleanly (59 genes remain, still 1 true DEG).
    exclude_proto = Protocol(
        "de_auroc_exc", M.de_auroc, "de", space=spaces.full() - spaces.own_target(), reference="control"
    )
    gt_exc = ctx.view("pertA", "gt_all_cells", exclude_proto)
    assert gt_exc.statistic.size == 59
    assert int((gt_exc.pvalue_adj < 0.05).sum()) == 1


def test_de_protocol_applies_subset_space_to_gene_universe(predictions_factory):
    adata = make_dataset()
    adata.var_names = ["pertA", "pertB", "pertC", "pertD", *[f"g{i}" for i in range(56)]]
    pred = predictions_factory(adata, kind="perfect")

    no_target = Protocol(
        "de_f1_no_target",
        partial(M.de_f1, padj=0.05),
        "de",
        space=spaces.full() - spaces.own_target(),
        reference="control",
    )
    hvg_with_target = Protocol(
        "de_dir_hvg_target",
        M.de_direction_concordance,
        "de",
        space=spaces.hvg(20) | spaces.own_target(),
        reference="control",
    )
    prep = sp.prepare(adata, [no_target, hvg_with_target], subsample=400, seed=0, min_cells=10, workers=1)
    scored = sp.score(prep, no_target, pred)
    assert scored.aggregate["mean"] == pytest.approx(1.0)
    avail = sp.truth_availability(prep, [no_target, hvg_with_target])
    assert len(avail) == 8


def test_de_protocol_rejects_transform_space(dataset_adata):
    bad = Protocol("de_pca", M.de_auprc, "de", space=spaces.pca(5))
    prep = sp.prepare(dataset_adata, [], subsample=400, seed=0, min_cells=10, workers=1)
    with pytest.raises(TypeError, match="gene-subset space"):
        sp.truth_availability(prep, bad)


def test_all_de_metrics_default_to_significance_ranking():
    import inspect

    de_fns = [
        fn
        for name, fn in inspect.getmembers(M, inspect.isfunction)
        if name.startswith("de_") and fn.__module__ == M.__name__
    ]
    assert len(de_fns) == 11
    for fn in de_fns:
        assert inspect.signature(fn).parameters["rank_by"].default == "significance", fn.__name__
    assert inspect.signature(spaces.degs).parameters["rank_by"].default == "significance"


def test_significance_ranking_preserves_ties_and_column_order_invariance():
    # Flat prediction (all genes tied at stat=0, padj=1) must score exact chance regardless of gene order.
    truth_front = _de([5.0, -4.0, 0.1, -0.2, 0.0], [0.001, 0.01, 0.8, 0.9, 1.0])
    truth_back = _de([0.1, -0.2, 0.0, 5.0, -4.0], [0.8, 0.9, 1.0, 0.001, 0.01])
    flat = _de(np.zeros(5), np.ones(5))
    for truth in (truth_front, truth_back):
        assert M.de_auroc(truth, flat, None, rank_by="significance") == pytest.approx(0.5)
        assert M.de_auprc(truth, flat, None, rank_by="significance") == pytest.approx(2.0 / 5.0)
        assert M.de_overlap(truth, flat, None, k=2, rank_by="significance") == pytest.approx(2.0 / 5.0)
        assert M.de_overlap_at_truth_size(truth, flat, None, rank_by="significance") == pytest.approx(2.0 / 5.0)
        assert M.de_precision(truth, flat, None, top_k=2, rank_by="significance") == pytest.approx(2.0 / 5.0)
        assert M.de_recall(truth, flat, None, top_k=2, rank_by="significance") == pytest.approx(2.0 / 5.0)
        assert M.de_f1(truth, flat, None, top_k=2, rank_by="significance") == pytest.approx(2.0 / 5.0)
        # Hypergeometric expected Jaccard picking 2 of 5 against 2 positives: 0.1*1 + 0.6*(1/3) + 0.3*0 = 0.3
        assert M.de_jaccard(truth, flat, None, top_k=2, rank_by="significance") == pytest.approx(0.3)
    flat_outcome = M.de_overlap(flat, flat, None, k=2, rank_by="significance")
    assert isinstance(flat_outcome, MetricOutcome)
    assert flat_outcome.undefined_reason == "constant_ground_truth_de_statistic"

    # Permuting gene order with underflow (padj=0), BH plateau (padj=1), and exact ties stays invariant.
    gt_stat = np.array([10.0, -6.0, 3.0, 0.5, 0.0, 0.0, -0.1, 0.2])
    gt_padj = np.array([0.0, 0.0, 0.02, 0.4, 1.0, 1.0, 1.0, 0.8])
    pr_stat = np.array([12.0, -4.0, 1.0, 2.0, 0.0, 0.0, -0.5, 0.0])
    pr_padj = np.array([0.0, 0.0, 0.04, 0.5, 1.0, 1.0, 1.0, 1.0])
    truth = _de(gt_stat, gt_padj)
    pred = _de(pr_stat, pr_padj)
    base_auroc = M.de_auroc(truth, pred, None)
    base_auprc = M.de_auprc(truth, pred, None)

    # Underflowed padj=0 genes are still ordered by |statistic| (gene 0 > gene 1), and padj=1 plateau
    # breaks non-zero |statistic| (gene 6 > tied zero genes 4, 5, 7).
    scores = M._de_scores(pred, rank_by="significance")
    assert scores[0] > scores[1] > scores[2] > scores[3] > scores[6] > scores[4]
    assert scores[4] == scores[5] == scores[7]

    rng = np.random.default_rng(7)
    for _ in range(10):
        perm = rng.permutation(len(gt_stat))
        t_perm = _de(gt_stat[perm], gt_padj[perm])
        p_perm = _de(pr_stat[perm], pr_padj[perm])
        assert M.de_auroc(t_perm, p_perm, None) == pytest.approx(base_auroc)
        assert M.de_auprc(t_perm, p_perm, None) == pytest.approx(base_auprc)


def test_rank_by_absolute_effect_remains_selectable():
    # Gene 0 is significant with moderate |stat|; gene 2 is non-significant with large |stat|.
    truth = _de([3.0, 0.2, 0.1, -0.1], [0.001, 0.8, 0.9, 0.9])
    pred = _de([3.0, 0.2, 9.0, -0.1], [0.001, 0.8, 0.5, 0.9])
    assert M.de_auroc(truth, pred, None, rank_by="significance") == pytest.approx(1.0)
    assert M.de_auroc(truth, pred, None, rank_by="absolute_effect") == pytest.approx(2.0 / 3.0)
    assert M.de_overlap(truth, pred, None, k=1, rank_by="significance") == pytest.approx(1.0)
    assert M.de_overlap(truth, pred, None, k=1, rank_by="absolute_effect") == pytest.approx(0.0)


def test_effect_size_separates_lfc_from_welch_t_statistic_across_de_metrics():
    """When effect_size (LFC) and Welch t-statistics diverge, effect-ranked metrics use effect_size."""
    # Genes 0 & 1 are significant DEGs (padj < 0.05):
    #   g0: tiny LFC (+0.1), huge t (+20)
    #   g1: huge LFC (+3.0), moderate t (+4)
    #   g2, g3: non-DE background
    truth = PerturbationDEResult(
        statistic=np.array([20.0, 4.0, 0.5, -0.2]),
        pvalue=np.array([1e-12, 1e-4, 0.6, 0.8]),
        pvalue_adj=np.array([1e-11, 2e-4, 0.8, 0.8]),
        effect_size=np.array([0.1, 3.0, 0.05, -0.02]),
    )
    # Prediction gets LFC order right ([0.1, 3.0, ...]) while its t-stats swap g1 and g2 ([20, 1, 8, -0.2]).
    pred_good_lfc = PerturbationDEResult(
        statistic=np.array([20.0, 1.0, 8.0, -0.2]),
        pvalue=np.array([1e-12, 0.3, 1e-6, 0.8]),
        pvalue_adj=np.array([1e-11, 0.4, 2e-6, 0.8]),
        effect_size=np.array([0.1, 3.0, 0.05, -0.02]),
    )

    # de_spearman correlates signed effect_size (1.0 on exact LFC match, even though t-stats disagree).
    assert M.de_spearman(truth, pred_good_lfc, None) == pytest.approx(1.0)
    assert M.de_spearman(truth, pred_good_lfc, None, degs_only=True) == pytest.approx(1.0)

    # DES / overlap_at_truth_size (N=2): top-2 predicted by |effect_size| is {g0, g1} -> 1.0;
    # top-2 predicted by significance is {g0, g2} -> 0.5.
    assert M.de_overlap_at_truth_size(truth, pred_good_lfc, None, rank_by="absolute_effect") == pytest.approx(1.0)
    assert M.de_overlap_at_truth_size(truth, pred_good_lfc, None, rank_by="significance") == pytest.approx(0.5)

    # Top-1 positive DEG: g1 under absolute_effect, g0 under significance.
    assert M.de_overlap(truth, pred_good_lfc, None, k=1, rank_by="absolute_effect") == pytest.approx(1.0)
    assert M.de_jaccard(truth, pred_good_lfc, None, top_k=1, rank_by="absolute_effect") == pytest.approx(1.0)
    assert M.de_jaccard(truth, pred_good_lfc, None, top_k=1, rank_by="significance") == pytest.approx(1.0)

    # Zero-variance constant prediction shift (t collapsed to 0, non-zero positive effect_size) keeps sign +1.
    zero_var_pred = PerturbationDEResult(
        statistic=np.zeros(4),
        pvalue=np.ones(4),
        pvalue_adj=np.ones(4),
        effect_size=np.array([0.1, 3.0, 0.0, 0.0]),
    )
    assert M.de_direction_concordance(truth, zero_var_pred, None) == pytest.approx(1.0)


def test_top_k_tie_sharing_and_edge_guards_are_permutation_and_scale_invariant():
    # Ground truth has 1 strict DEG + 3 tied DEGs competing for 1 remaining top_k=2 slot, plus 2 background genes.
    gt_stat = np.array([8.0, 4.0, -4.0, 4.0, 0.2, 0.0])
    gt_padj = np.array([1e-6, 0.01, 0.01, 0.01, 0.8, 1.0])
    pr_stat = np.array([7.0, 5.0, 2.0, 2.0, -0.1, 0.0])
    pr_padj = np.array([1e-5, 0.02, 0.2, 0.2, 0.9, 1.0])
    gt = _de(gt_stat, gt_padj)
    pr = _de(pr_stat, pr_padj)

    fns = [
        partial(M.de_auroc, top_k=2),
        partial(M.de_auprc, top_k=2),
        partial(M.de_overlap, k=2),
        partial(M.de_overlap_at_truth_size, top_k=2),
        partial(M.de_recall, top_k=2),
        partial(M.de_precision, top_k=2),
        partial(M.de_f1, top_k=2),
        partial(M.de_macro_f1, top_k=2),
        partial(M.de_jaccard, top_k=2),
    ]
    baseline = [fn(gt, pr, None) for fn in fns]
    rng = np.random.default_rng(13)
    for _ in range(8):
        perm = rng.permutation(len(gt_stat))
        gt_p = _de(gt_stat[perm], gt_padj[perm])
        pr_p = _de(pr_stat[perm], pr_padj[perm])
        for fn, exp in zip(fns, baseline, strict=True):
            assert fn(gt_p, pr_p, None) == pytest.approx(exp)

    # Raw 1-D negative prediction score vectors (e.g. log-p-values) preserve exact monotone ranking.
    gt_for_neg = _de([8.0, 5.0, 1.0, 0.5, 0.2, 0.1], [1e-6, 1e-4, 0.2, 0.5, 0.8, 0.9])
    neg_scores = np.array([-0.001, -0.01, -1.0, -2.0, -5.0, -10.0])
    assert M.de_overlap(gt_for_neg, neg_scores, None, k=2) == pytest.approx(1.0)

    # Empty gene space and zero significant truth DEGs return structured undefined outcomes.
    empty = _de(np.empty(0), np.empty(0))
    for fn in (M.de_spearman, M.de_jaccard, M.de_overlap):
        out = fn(empty, empty, None)
        assert isinstance(out, MetricOutcome) and out.undefined_reason == "empty_gene_space"
    no_sig = _de(np.array([1.2, -0.8, 0.3]), np.array([0.4, 0.6, 0.9]))
    pr_p = _de(np.array([2.0, 1.0, 0.5]), np.array([0.01, 0.2, 0.8]))
    for out_jac in (M.de_jaccard(no_sig, pr_p, None), M.de_jaccard(no_sig, pr_p, None, top_k=2)):
        assert isinstance(out_jac, MetricOutcome) and out_jac.undefined_reason == "no_ground_truth_positive_degs"

    # padj=None direction concordance ignores exact-zero truth effects so flat zero vs zero is undefined.
    flat3 = _de(np.zeros(3), np.ones(3))
    out_dir = M.de_direction_concordance(flat3, flat3, None, padj=None)
    assert isinstance(out_dir, MetricOutcome) and out_dir.undefined_reason == "no_ground_truth_positive_degs"
