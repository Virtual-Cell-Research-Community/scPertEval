r"""Evaluation-protocol metrics — pure functions, one per protocol.

Each metric receives ``(gt, prediction, ctx)`` and returns a scalar score:

- ``gt`` — ground-truth datapoint (representation-dependent, see below).
- ``prediction`` — the control or predicted datapoint in the same format as ``gt``.
- ``ctx`` — :class:`~scperteval.context.Context` providing dataset access and cached computations.

Two protocol fields control what the metric receives:

**representation** — the shape of each datapoint:

- ``"centroid"`` — 1-D pseudobulk vector, shape ``(G,)``.
- ``"population"`` — cell matrix, shape ``(n, G)``.
- ``"de"`` — :class:`~scperteval.types.PerturbationDEResult` for both ground truth and candidate.

**scope** — how many perturbations the metric sees at once:

- ``"perturbation"`` (default) — called once per perturbation; returns a scalar.
- ``"dataset"`` — called once with every perturbation's ``(gt, prediction)``; returns one score per perturbation (e.g. :func:`rank_retrieval`).
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, explained_variance_score, r2_score, roc_auc_score

from ..blocks.de import effect_values, mejia_weights
from ..blocks.spaces import SubsetSpace, resolve_space
from ..types import MetricOutcome

# --- shared parameter blocks, substituted into docstrings at decoration time ---

_CENTROID = """\
gt : numpy.ndarray
    Ground-truth pseudobulk profile, shape ``(G,)``.
prediction : numpy.ndarray
    Predicted pseudobulk profile, shape ``(G,)``.
ctx : Context
    Unused; present for signature compatibility."""

_CENTROID_W = """\
gt : numpy.ndarray
    Ground-truth pseudobulk profile, shape ``(G,)``.
prediction : numpy.ndarray
    Predicted pseudobulk profile, shape ``(G,)``.
ctx : Context
    Per-run context; used to read the ground-truth DE effect sizes for the per-gene weights."""

_POPULATION = """\
gt : numpy.ndarray
    Ground-truth cell matrix, shape ``(n, G)``.
prediction : numpy.ndarray
    Predicted cell matrix, shape ``(m, G)``.
ctx : Context
    Unused; present for signature compatibility."""

_DATASET = """\
gt : list of numpy.ndarray
    Ground-truth centroids, one per perturbation, each shape ``(G,)``.
prediction : list of numpy.ndarray
    Predicted centroids, one per perturbation, each shape ``(G,)``.
ctx : Context
    Unused; present for signature compatibility."""

_DE = """\
gt : ~scperteval.types.PerturbationDEResult
    Ground-truth DE result with signed ``statistic``, ``pvalue_adj``, and optional ``effect_size``.
prediction : ~scperteval.types.PerturbationDEResult
    Candidate DE result with signed ``statistic``, ``pvalue_adj``, and optional ``effect_size``.
ctx : Context
    Unused; present for signature compatibility."""


def _doc(**subs):
    """Decorator that substitutes %(key)s placeholders, propagating surrounding indentation.

    Python's ``%`` substitution only indents the first line of a multi-line value.
    This decorator detects the column position of each placeholder and re-indents all
    continuation lines to match, so the substituted text stays inside the RST section.
    """

    def deco(fn):
        doc = fn.__doc__
        for key, value in subs.items():
            placeholder = f"%({key})s"
            while placeholder in doc:
                idx = doc.index(placeholder)
                line_start = doc.rfind("\n", 0, idx) + 1
                indent = " " * (idx - line_start)
                indented = ("\n" + indent).join(value.split("\n"))
                doc = doc[:idx] + indented + doc[idx + len(placeholder) :]
        fn.__doc__ = doc
        return fn

    return deco


def _metric(representation: str, better: str, perfect: float, *, scope: str = "perturbation"):
    """Attach intrinsic ``(representation, scope, better, perfect)`` metadata to a built-in metric."""

    def deco(fn):
        fn._scperteval_metric = (representation, scope, better, perfect)
        return fn

    return deco


def _mejia_space_weights(ctx, exp: float, reference: str) -> np.ndarray:
    """Compute Mejia DEG weights aligned to the active protocol's gene-subset space."""
    s = ctx.de(ctx.current_pert, ctx.cfg.truth, reference).statistic
    space = getattr(ctx, "current_space", None)
    if space is not None:
        sp = resolve_space(space)
        if not isinstance(sp, SubsetSpace):
            raise TypeError(f"DE-weighted centroid metrics require a gene-subset space, got {space!r}")
        keep = sp.select(ctx, ctx.current_pert)
        if not (isinstance(keep, slice) and keep == slice(None)):
            s = s[keep]
    return mejia_weights(s, exp=exp)


def _sq_dists(X, Y):
    """Pairwise squared euclidean distances via ||x||^2 + ||y||^2 - 2 x.y.

    Routed through a BLAS matrix product, which releases the GIL so the
    per-perturbation thread pool actually parallelises.
    """
    xx = np.einsum("ij,ij->i", X, X)
    yy = np.einsum("ij,ij->i", Y, Y)
    sq = xx[:, None] + yy[None, :] - 2.0 * (X @ Y.T)
    return np.maximum(sq, 0.0)


def _within_unbiased(sq, n):
    """Unbiased (U-statistic) mean within-population euclidean distance."""
    if n <= 1:
        return 0.0
    return float(np.sqrt(sq).sum() / (n * (n - 1)))


def _is_constant(x) -> bool:
    return len(x) < 2 or bool(np.ptp(x) == 0)


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID)
def pearson(gt, prediction, ctx):
    r"""Pearson correlation between pseudobulk profiles.

    .. math::

        r = \frac{\sum_g (gt_g - \bar{gt})(pred_g - \bar{pred})}{
                  \sqrt{\sum_g (gt_g - \bar{gt})^2 \cdot \sum_g (pred_g - \bar{pred})^2}}

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Pearson r in [-1, 1]; 1 is perfect. Returns ``nan`` for constant ground truth
        and ``0.0`` for a constant prediction against varying ground truth.
    """
    if _is_constant(gt):
        return float("nan")
    if _is_constant(prediction):
        return 0.0
    return float(np.corrcoef(gt, prediction)[0, 1])


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID)
def spearman(gt, prediction, ctx):
    """Spearman rank correlation between pseudobulk profiles.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Spearman ρ in [-1, 1]; 1 is perfect. Returns ``nan`` for constant ground truth
        and ``0.0`` for a constant prediction against varying ground truth.
    """
    if np.ptp(gt) == 0:
        return float("nan")
    if np.ptp(prediction) == 0:
        return 0.0
    result: Any = spearmanr(gt, prediction)
    return float(result.statistic)


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID)
def cosine(gt, prediction, ctx):
    """Cosine similarity between pseudobulk profiles.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Cosine similarity in [-1, 1]; 1 is perfect. Returns ``nan`` for a zero
        ground-truth vector and ``0.0`` for a zero prediction against non-zero ground truth.
    """
    gt_norm = float(np.linalg.norm(gt))
    if gt_norm == 0.0:
        return float("nan")
    pred_norm = float(np.linalg.norm(prediction))
    if pred_norm == 0.0:
        return 0.0
    return float(np.dot(gt, prediction) / (gt_norm * pred_norm))


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID)
def squared_pearson(gt, prediction, ctx):
    """Squared Pearson correlation between pseudobulk profiles.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Squared Pearson r² in [0, 1]; 1 is perfect.
    """
    value = pearson(gt, prediction, ctx)
    return value * value


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID)
def r2(gt, prediction, ctx):
    r"""Coefficient of determination between pseudobulk profiles.

    .. math::

        R^2 = 1 - \frac{\sum_g (gt_g - pred_g)^2}{\sum_g (gt_g - \bar{gt})^2}

    Unlike :func:`pearson`, this penalises bias and scale errors, not just linear
    association — a prediction that is perfectly correlated with, but off-scale from, the
    ground truth still loses R² :cite:p:`Miller_2025`.

    Deliberately unbounded below, matching :cite:t:`Mejia_2025`'s reference implementation:
    a prediction that ignores the perturbation is guaranteed :math:`\leq 0` (their Appendix B),
    and how far below tells you how badly it failed. Clipping that range would erase the
    property R² is chosen for, and would distort the DRF of both controls at once.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        R² ≤ 1; 1 is perfect, 0 matches the mean baseline, negative is worse than it.
    """
    if _is_constant(gt):
        return float("nan")
    return float(r2_score(gt, prediction))


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID)
def clipped_r2(gt, prediction, ctx):
    """Coefficient of determination clipped to ``[0, 1]``.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Clipped R² in [0, 1]; 1 is perfect.
    """
    return float(np.clip(r2(gt, prediction, ctx), 0.0, 1.0))


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID)
def explained_variance(gt, prediction, ctx):
    """Explained-variance regression score between pseudobulk profiles.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Explained variance ≤ 1; 1 is perfect.
    """
    if _is_constant(gt):
        return float("nan")
    return float(explained_variance_score(gt, prediction))


@_metric("centroid", "lower", 0.0)
@_doc(params=_CENTROID)
def mse(gt, prediction, ctx):
    r"""Mean squared error between pseudobulk profiles.

    .. math::

        \text{MSE} = \frac{1}{G}\sum_{g=1}^G (gt_g - pred_g)^2

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Non-negative MSE; 0 is perfect.
    """
    return float(np.mean((gt - prediction) ** 2))


@_metric("centroid", "lower", 0.0)
@_doc(params=_CENTROID)
def mae(gt, prediction, ctx):
    """Mean absolute error between pseudobulk profiles.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Non-negative MAE; 0 is perfect.
    """
    return float(np.mean(np.abs(gt - prediction)))


@_metric("centroid", "lower", 0.0)
@_doc(params=_CENTROID)
def l2(gt, prediction, ctx):
    r"""Euclidean distance between pseudobulk profiles.

    .. math::

        \ell_2 = \sqrt{\sum_{g=1}^G (gt_g - pred_g)^2}

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Non-negative Euclidean distance; 0 is perfect.
    """
    return float(np.sqrt(np.sum((gt - prediction) ** 2)))


@_metric("centroid", "lower", 0.0)
@_doc(params=_CENTROID_W)
def weighted_mse(gt, prediction, ctx, exp=2.0, *, reference: str = "all_perturbed"):
    r"""MSE weighted by ground-truth effect size raised to ``exp``.

    Weights are min-max normalised per-gene; high-effect genes contribute more.

    .. math::

        \text{wMSE} = \sum_g w_g \,(gt_g - pred_g)^2, \quad
        w_g \propto |s_g|^{\text{exp}} / \sum_{g'} |s_{g'}|^{\text{exp}}

    where :math:`s_g` is the ground-truth DE t-statistic for gene :math:`g`.

    Parameters
    ----------
    %(params)s
    exp : float
        Exponent applied to the effect-size weights (default 2.0).
    reference : str, optional
        Reference population for the ground-truth DE weights (default ``"all_perturbed"``).

    Returns
    -------
    float
        Non-negative weighted MSE; 0 is perfect.
    """
    # Mejia DEG weights: min-max normalised absolute GT effect size (the ground-truth DE is cached
    # in ctx.de, keyed by GT source and method), raised to `exp`, aligned to the active subset space.
    w = _mejia_space_weights(ctx, exp=exp, reference=reference)
    return float(np.sum(w * (gt - prediction) ** 2))


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID_W)
def weighted_pearson(gt, prediction, ctx, exp=2.0, *, reference: str = "all_perturbed"):
    r"""Pearson correlation weighted by ground-truth effect size raised to ``exp``.

    Same per-gene weights as :func:`weighted_mse`, applied as a weighted covariance instead of a
    weighted squared error — the "weighted Pearson Delta" of :cite:t:`Vollenweider_2026`.

    Assumes the weights sum to 1, which :func:`~scperteval.blocks.de.mejia_weights` guarantees
    (:cite:t:`Mejia_2025` normalises them as step (v) of its weight definition, and its reference
    implementation divides by the weight sum at point of use). That is what lets the weighted
    means below be written as ``sum(w * x)``. Weights that do not sum to 1 need every term
    divided by ``w.sum()`` — the general form in :cite:t:`Vollenweider_2026` — otherwise the
    means are scaled wrongly and the correlation is not bounded to [-1, 1].

    .. math::

        r_w = \frac{\sum_g w_g (gt_g - \bar{gt}_w)(pred_g - \bar{pred}_w)}
                   {\sqrt{\sum_g w_g (gt_g - \bar{gt}_w)^2 \cdot \sum_g w_g (pred_g - \bar{pred}_w)^2}}

    Parameters
    ----------
    %(params)s
    exp : float
        Exponent applied to the effect-size weights (default 2.0).
    reference : str, optional
        Reference population for the ground-truth DE weights (default ``"all_perturbed"``).

    Returns
    -------
    float
        Weighted Pearson r in [-1, 1]; 1 is perfect. ``nan`` if either weighted variance is 0.
    """
    w = _mejia_space_weights(ctx, exp=exp, reference=reference)
    d_gt, d_pred = gt - np.sum(w * gt), prediction - np.sum(w * prediction)
    var_gt, var_pred = np.sum(w * d_gt**2), np.sum(w * d_pred**2)
    if _is_constant(gt) or not (var_gt > 0):
        return float("nan")
    if _is_constant(prediction) or not (var_pred > 0):
        return 0.0
    return float(np.sum(w * d_gt * d_pred) / np.sqrt(var_gt * var_pred))


@_metric("centroid", "higher", 1.0)
@_doc(params=_CENTROID_W)
def weighted_r2(gt, prediction, ctx, exp=2.0, *, reference: str = "all_perturbed"):
    r"""Coefficient of determination weighted by ground-truth effect size raised to ``exp``.

    Same per-gene weights as :func:`weighted_mse`, passed straight to scikit-learn's
    weighted :math:`R^2` — the :math:`R_w^2(\Delta)` of :cite:t:`Mejia_2025`, which
    :cite:t:`Miller_2025` adopts as the "continuous weighting" variant of :func:`r2`.
    Unbounded below, as :func:`r2` is.

    Parameters
    ----------
    %(params)s
    exp : float
        Exponent applied to the effect-size weights (default 2.0).
    reference : str, optional
        Reference population for the ground-truth DE weights (default ``"all_perturbed"``).

    Returns
    -------
    float
        Weighted R² ≤ 1; 1 is perfect. ``nan`` if every weight is 0.
    """
    w = _mejia_space_weights(ctx, exp=exp, reference=reference)
    if not (w.sum() > 0) or _is_constant(gt):
        return float("nan")
    return float(r2_score(gt, prediction, sample_weight=w))


@_metric("population", "lower", 0.0)
@_doc(params=_POPULATION)
def energy_distance(gt, prediction, ctx):
    r"""Székely–Rizzo energy distance with bias-corrected within-population terms.

    .. math::

        E(X, Y) = 2\,\mathbb{E}[\|X - Y\|]
                  - \mathbb{E}[\|X - X'\|] - \mathbb{E}[\|Y - Y'\|]

    Within-population terms use the unbiased (U-statistic) estimator.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        Unbiased energy distance (may be slightly negative due to estimation variance);
        0 is perfect (identical distributions). Returns ``nan`` if either population is empty.
    """
    if len(gt) == 0 or len(prediction) == 0:
        return float("nan")
    X = gt.astype(np.float64)
    Y = prediction.astype(np.float64)
    cross = np.sqrt(_sq_dists(X, Y)).mean()
    xx = _within_unbiased(_sq_dists(X, X), len(X))
    yy = _within_unbiased(_sq_dists(Y, Y), len(Y))
    return float(2.0 * cross - xx - yy)


@_metric("population", "lower", 0.0)
@_doc(params=_POPULATION)
def unbiased_mmd_median(gt, prediction, ctx):
    r"""Unbiased RBF-MMD² with reference median-heuristic bandwidth (Gretton 2012).

    .. math::

        \widehat{\text{MMD}}^2(X, Y)
        = \frac{1}{n(n-1)} \sum_{i \neq j} k(x_i, x_j)
        + \frac{1}{m(m-1)} \sum_{i \neq j} k(y_i, y_j)
        - \frac{2}{nm} \sum_{i,j} k(x_i, y_j)

    with :math:`k(x,y) = \exp(-\|x-y\|^2 / 2\sigma^2)` and :math:`\sigma` the median
    pairwise off-diagonal Euclidean distance over the ground-truth sample :math:`X`
    (falling back to the median over positive off-diagonal distances in :math:`X` when
    ties make the full median zero, and :math:`\sigma = 1` when :math:`X` is constant),
    keeping the RKHS kernel fixed across candidate predictions and calibration controls.

    Parameters
    ----------
    %(params)s

    Returns
    -------
    float
        MMD² (may be slightly negative due to estimation variance); 0 is perfect.
        Returns ``nan`` if either population has fewer than 2 cells.
    """
    if len(gt) < 2 or len(prediction) < 2:
        return float("nan")
    X = gt.astype(np.float64)
    Y = prediction.astype(np.float64)
    nx, ny = len(X), len(Y)
    sq_xx = _sq_dists(X, X)
    off_euc = np.sqrt(sq_xx[~np.eye(nx, dtype=bool)])
    sigma = float(np.median(off_euc))
    if sigma <= 0:
        pos_euc = off_euc[off_euc > 0]
        sigma = float(np.median(pos_euc)) if pos_euc.size > 0 else 1.0
    gamma = 1.0 / (2.0 * sigma * sigma)
    k_xx = np.exp(-gamma * sq_xx)
    k_yy = np.exp(-gamma * _sq_dists(Y, Y))
    k_xy = np.exp(-gamma * _sq_dists(X, Y))
    xx = (k_xx.sum() - np.trace(k_xx)) / (nx * (nx - 1))
    yy = (k_yy.sum() - np.trace(k_yy)) / (ny * (ny - 1))
    return float(xx + yy - 2.0 * k_xy.mean())


@_metric("population", "lower", 0.0)
@_doc(params=_POPULATION)
def sinkhorn_w2(gt, prediction, ctx, blur=0.05):
    r"""Debiased Sinkhorn 2-Wasserstein distance (geomloss, p=2).

    .. math::

        W_2(X, Y) = \sqrt{2\,S_\varepsilon(X, Y)}

    where :math:`S_\varepsilon` is the debiased Sinkhorn divergence with blur
    :math:`\varepsilon`. Requires ``geomloss`` and ``torch``.

    Parameters
    ----------
    %(params)s
    blur : float
        Sinkhorn entropic regularisation parameter (default 0.05).

    Returns
    -------
    float
        W2 distance >= 0; 0 is perfect.
        Returns ``nan`` if either population is empty, and ``0.0`` when both
        populations collapse to a single identical point.
    """
    if len(gt) == 0 or len(prediction) == 0:
        return float("nan")
    try:
        import torch  # pyright: ignore[reportMissingImports]  # optional `sinkhorn` extra
        from geomloss import SamplesLoss  # pyright: ignore[reportMissingImports]
    except ModuleNotFoundError as e:  # torch/geomloss are the optional `sinkhorn` extra
        raise ModuleNotFoundError(
            "The 'sinkhorn_w2' protocol needs the optional Sinkhorn/optimal-transport dependencies "
            "(torch, geomloss). Install them with:  pip install 'scperteval[sinkhorn]'"
        ) from e

    gt_arr = np.ascontiguousarray(gt, dtype=np.float32)
    pred_arr = np.ascontiguousarray(prediction, dtype=np.float32)
    if gt_arr.shape[1] == 0:
        return float("nan")
    if np.all(gt_arr == gt_arr[:1]) and np.all(pred_arr == gt_arr[:1]):
        return 0.0

    loss = SamplesLoss(loss="sinkhorn", p=2, blur=blur, debias=True, backend="tensorized")
    Xt = torch.as_tensor(gt_arr, dtype=torch.float32)
    Yt = torch.as_tensor(pred_arr, dtype=torch.float32)
    a = torch.full((len(gt_arr),), 1.0 / len(gt_arr), dtype=torch.float32)
    b = torch.full((len(pred_arr),), 1.0 / len(pred_arr), dtype=torch.float32)
    with torch.no_grad():
        val = float(loss(a, Xt, b, Yt))
    return float(np.sqrt(max(2.0 * val, 0.0)))


@_metric("centroid", "lower", 0.0, scope="dataset")
@_doc(params=_DATASET)
def rank_retrieval(gt, prediction, ctx, transpose=False):
    r"""Cross-perturbation retrieval rank — dataset-scope metric, lower is better.

    Builds the ``(n x n)`` squared-distance matrix between all predicted and ground-truth
    centroids, then reads off the diagonal rank (column-wise by default).

    .. math::

        \text{rank}(a) = \frac{\text{rank}_{\text{col}}(D_{aa})}{n - 1}, \quad
        D_{ij} = \|P_i - G_j\|^2

    where :math:`P_i` and :math:`G_j` are the predicted and ground-truth centroids.
    ``transpose_rank`` transposes the matrix first (each prediction ranked among all GTs).
    Exact distance ties receive their analytical mid-rank so constant baselines score
    ``0.5`` deterministically without row-order jitter.

    Parameters
    ----------
    %(params)s
    transpose : bool
        If ``True``, rank row-wise (each prediction vs all GTs) instead of column-wise.

    Returns
    -------
    np.ndarray
        Per-perturbation normalised rank in [0, 1]; 0 is a perfect top-1 retrieval.
    """
    G = np.vstack(gt).astype(np.float64, copy=False)
    P = np.vstack(prediction).astype(np.float64, copy=False)
    n = G.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    candidates, queries = (G, P) if transpose else (P, G)
    # Compute distances once per unique candidate so BLAS batching cannot split exact ties.
    unique_candidates, inverse = np.unique(candidates, axis=0, return_inverse=True)
    sq = _sq_dists(unique_candidates, queries)[inverse.ravel()]

    diag = np.diag(sq)
    strictly_better = (sq < diag[None, :]).sum(axis=0)
    tied = (sq == diag[None, :]).sum(axis=0)
    return (strictly_better + 0.5 * (tied - 1)) / (n - 1)


@_metric("centroid", "higher", 1.0, scope="dataset")
@_doc(params=_DATASET)
def nir(gt, prediction, ctx):
    r"""Normalized Inverse Rank — dataset-scope, higher is better.

    Introduced by :cite:t:`Wu_2024` as the "transposed-rank" metric, and adopted under this name
    by :cite:t:`Miller_2025`. Exactly ``1 - transpose_rank``: :func:`rank_retrieval` with
    ``transpose=True`` (each prediction ranked among all ground-truth centroids), inverted so 1
    is a perfect top-1 retrieval and 0 is worst. Under DRF and BDS this reparameterisation
    cancels, so it scores identically to ``transpose_rank``; it is kept as its own metric for the
    published name and sign convention, and because other calibrators need not be invariant to
    it.

    .. math::

        \text{NIR} = 1 - \text{transpose\_rank}

    Parameters
    ----------
    %(params)s

    Returns
    -------
    np.ndarray
        Per-perturbation NIR in [0, 1]; 1 is a perfect top-1 retrieval.
    """
    return 1.0 - rank_retrieval(gt, prediction, ctx, transpose=True)


_DE_RANKINGS = ("absolute_effect", "significance")


def _de_check_finite(gt, prediction) -> MetricOutcome | None:
    """Validate finiteness of DE statistics, effect sizes, and p-values before computing a DE metric."""
    t_stat = np.asarray(gt.statistic, dtype=float)
    t_padj = np.asarray(gt.pvalue_adj, dtype=float)
    t_eff = effect_values(gt)
    if not (np.isfinite(t_stat).all() and np.isfinite(t_padj).all() and np.isfinite(t_eff).all()):
        return MetricOutcome(float("nan"), "non_finite_ground_truth_de_statistic")
    if hasattr(prediction, "statistic"):
        p_stat = np.asarray(prediction.statistic, dtype=float)
        p_padj = np.asarray(prediction.pvalue_adj, dtype=float)
        p_eff = effect_values(prediction)
        if not (np.isfinite(p_stat).all() and np.isfinite(p_padj).all() and np.isfinite(p_eff).all()):
            return MetricOutcome(float("nan"), "non_finite_prediction_de_statistic")
    elif not np.isfinite(np.asarray(prediction, dtype=float)).all():
        return MetricOutcome(float("nan"), "non_finite_prediction_de_statistic")
    return None


def _de_scores(result, rank_by: str = "significance") -> np.ndarray:
    """Continuous per-gene scores whose descending order is the DE ranking.

    For ``rank_by="significance"``, returns tie-preserving dense ranks over
    ``(pvalue_adj ASC, |statistic| DESC)`` so identical ``(pvalue_adj, |statistic|)``
    pairs stay tied (keeping ROC/PR curves invariant to gene column order).
    For ``rank_by="absolute_effect"``, returns ``|effect_size|`` (``|mean_target - mean_reference|``,
    falling back to ``|statistic|`` when ``effect_size`` is unset).
    """
    if rank_by not in _DE_RANKINGS:
        raise ValueError(f"unknown rank_by {rank_by!r}; expected {list(_DE_RANKINGS)}")
    if not hasattr(result, "statistic"):
        return np.asarray(result, dtype=float)
    if rank_by == "significance":
        abs_stat = np.abs(np.asarray(result.statistic, dtype=float))
        if abs_stat.size == 0:
            return abs_stat
        padj = np.asarray(result.pvalue_adj, dtype=float)
        order = np.lexsort((-abs_stat, padj))
        padj_s = padj[order]
        abs_s = abs_stat[order]
        changed = np.empty(order.size, dtype=bool)
        changed[0] = False
        changed[1:] = (padj_s[1:] != padj_s[:-1]) | (abs_s[1:] != abs_s[:-1])
        scores = np.empty(order.size, dtype=float)
        scores[order] = -np.cumsum(changed).astype(float)
        return scores
    return np.abs(effect_values(result))


def _de_top_weights(scores: np.ndarray, k: int) -> np.ndarray:
    """Order-invariant top-``k`` inclusion weights in ``[0, 1]`` summing to ``min(k, len(scores))``."""
    n = len(scores)
    if n == 0 or k <= 0:
        return np.zeros(n, dtype=float)
    eff_k = min(k, n)
    if eff_k == n:
        return np.ones(n, dtype=float)
    threshold = float(np.partition(scores, -eff_k)[-eff_k])
    strict = scores > threshold
    tied = scores == threshold
    remaining = eff_k - int(strict.sum())
    weights = np.zeros(n, dtype=float)
    weights[strict] = 1.0
    weights[tied] = remaining / int(tied.sum())
    return weights


def _de_truth_weights(
    result,
    *,
    padj: float | None = 0.05,
    top_k: int | None = None,
    rank_by: str = "significance",
) -> np.ndarray | MetricOutcome:
    """Order-invariant ground-truth positive DEG inclusion weights in ``[0, 1]``."""
    if padj is not None and not 0 < padj <= 1:
        raise ValueError("padj must be in (0, 1]")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")
    if rank_by not in _DE_RANKINGS:
        raise ValueError(f"unknown rank_by {rank_by!r}; expected {list(_DE_RANKINGS)}")
    stat = np.asarray(result.statistic, dtype=float)
    n = len(stat)
    if n == 0:
        return MetricOutcome(float("nan"), "empty_gene_space")
    pvals = np.asarray(result.pvalue_adj, dtype=float)
    mask = np.ones(n, dtype=bool) if padj is None else (pvals < padj)
    if top_k is None:
        return mask.astype(float)
    scores = _de_scores(result, rank_by)
    if padj is None and top_k < n and np.ptp(scores) == 0:
        return MetricOutcome(float("nan"), "constant_ground_truth_de_statistic")
    candidates = np.flatnonzero(mask)
    if candidates.size <= top_k:
        return mask.astype(float)
    out = np.zeros(n, dtype=float)
    out[candidates] = _de_top_weights(scores[candidates], top_k)
    return out


def _de_pred_weights(
    prediction,
    *,
    padj: float | None = 0.05,
    top_k: int | None = None,
    rank_by: str = "significance",
) -> np.ndarray:
    """Order-invariant predicted positive DEG inclusion weights in ``[0, 1]``."""
    if top_k is not None:
        scores = _de_scores(prediction, rank_by)
        return _de_top_weights(scores, top_k)
    if padj is None:
        return np.ones(len(prediction.pvalue_adj), dtype=float)
    return (np.asarray(prediction.pvalue_adj, dtype=float) < padj).astype(float)


def _soft_binary_f1(w_truth: np.ndarray, w_pred: np.ndarray, *, positive: bool = True) -> float:
    t = w_truth if positive else (1.0 - w_truth)
    p = w_pred if positive else (1.0 - w_pred)
    tp = float(np.dot(t, p))
    denom = float(t.sum() + p.sum())
    return 0.0 if denom == 0.0 else (2.0 * tp) / denom


def _expected_jaccard_one_side(m: int, k_eff: int, b_p: int, r_p: int, t_a: int, t_b: int) -> float:
    if b_p == 0:
        inter = t_a
        union = m + k_eff - inter
        return 1.0 if union == 0 else inter / union
    from scipy.stats import hypergeom

    h = np.arange(max(0, r_p - (b_p - t_b)), min(r_p, t_b) + 1)
    probs = hypergeom.pmf(h, b_p, t_b, r_p)
    inter_arr = t_a + h
    union_arr = m + k_eff - inter_arr
    return float(np.dot(probs, np.where(union_arr == 0, 1.0, inter_arr / union_arr)))


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_auprc(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Area under the precision-recall curve for DEG recovery.

    Parameters
    ----------
    %(params)s
    padj : float or None, optional
        Adjusted p-value cutoff defining ground-truth positive DEGs (default 0.05).
    top_k : int or None, optional
        Cap the ground-truth positive set to the top ``top_k`` genes.
    rank_by : {"significance", "absolute_effect"}, optional
        Ranking criterion for prediction scores and optional ``top_k`` cap (default ``"significance"``).

    Returns
    -------
    float or ~scperteval.types.MetricOutcome
        AUPRC in [0, 1]; higher is better. Returns an undefined outcome when there are no
        ground-truth positive DEGs or when every gene in the universe is positive.
    """
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    m = round(float(w_t.sum()))
    if m == 0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    if m == w_t.size:
        return MetricOutcome(float("nan"), "single_ground_truth_class")
    scores = _de_scores(prediction, rank_by)
    tied = (w_t > 0.0) & (w_t < 1.0)
    if not tied.any():
        return float(average_precision_score(w_t > 0.5, scores))
    b = int(tied.sum())
    r = round(float(w_t[tied].sum()))
    pair_bt = (r * (r - 1)) / (b * (b - 1)) if b > 1 else 0.0
    _, inv = np.unique(-scores, return_inverse=True)
    inv = inv.ravel()
    cum_n = np.cumsum(np.bincount(inv))
    strict_mask = w_t == 1.0
    cum_strict = np.cumsum(np.bincount(inv, weights=strict_mask.astype(float)))
    cum_bt = np.cumsum(np.bincount(inv, weights=tied.astype(float)))
    e_num = np.where(
        strict_mask,
        cum_strict[inv] + (r / b) * cum_bt[inv],
        np.where(tied, (r / b) * (1.0 + cum_strict[inv]) + pair_bt * (cum_bt[inv] - 1.0), 0.0),
    )
    return float(np.sum(e_num / cum_n[inv]) / m)


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_auroc(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Area under the ROC curve for DEG recovery.

    Parameters
    ----------
    %(params)s
    padj : float or None, optional
        Adjusted p-value cutoff defining ground-truth positive DEGs (default 0.05).
    top_k : int or None, optional
        Cap the ground-truth positive set to the top ``top_k`` genes.
    rank_by : {"significance", "absolute_effect"}, optional
        Ranking criterion for prediction scores and optional ``top_k`` cap (default ``"significance"``).

    Returns
    -------
    float or ~scperteval.types.MetricOutcome
        AUROC in [0, 1]; higher is better. Returns an undefined outcome when ground-truth
        labels contain only a single class.
    """
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    m = round(float(w_t.sum()))
    if m == 0 or m == w_t.size:
        return MetricOutcome(float("nan"), "single_ground_truth_class")
    scores = _de_scores(prediction, rank_by)
    tied = (w_t > 0.0) & (w_t < 1.0)
    if not tied.any():
        return float(cast(float, roc_auc_score(w_t > 0.5, scores)))
    y_dup = np.concatenate([np.ones(w_t.size, dtype=int), np.zeros(w_t.size, dtype=int)])
    s_dup = np.concatenate([scores, scores])
    sw = np.concatenate([w_t, 1.0 - w_t])
    keep = sw > 0.0
    return float(cast(float, roc_auc_score(y_dup[keep], s_dup[keep], sample_weight=sw[keep])))


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_overlap(gt, prediction, ctx, k: int = 50, *, rank_by: str = "significance"):
    r"""Top-k overlap between ground-truth and predicted DE gene rankings.

    .. math::

        \text{Overlap}_k
        = \frac{|\text{top-}k(gt) \cap \text{top-}k(pred)|}{k}

    Parameters
    ----------
    %(params)s
    k : int
        Number of top genes to intersect (default 50).
    rank_by : {"significance", "absolute_effect"}, optional
        Ranking criterion (default ``"significance"``).

    Returns
    -------
    float or ~scperteval.types.MetricOutcome
        Fraction of top-k genes shared, in [0, 1]; higher is better.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    truth_scores = _de_scores(gt, rank_by)
    pred_scores = _de_scores(prediction, rank_by)
    eff_k = min(k, truth_scores.size)
    if eff_k == 0:
        return MetricOutcome(float("nan"), "empty_gene_space")
    if np.ptp(truth_scores) == 0:
        return MetricOutcome(float("nan"), "constant_ground_truth_de_statistic")
    w_truth = _de_top_weights(truth_scores, eff_k)
    w_pred = _de_top_weights(pred_scores, eff_k)
    return float(np.dot(w_truth, w_pred) / eff_k)


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_overlap_at_truth_size(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Overlap between ground-truth positive DEGs and the top-N predicted DEGs (N = truth DEG count)."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    n = round(float(w_t.sum()))
    if n == 0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    if n == w_t.size:
        return MetricOutcome(float("nan"), "single_ground_truth_class")
    w_pred = _de_top_weights(_de_scores(prediction, rank_by), n)
    return float(np.dot(w_t, w_pred) / n)


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_direction_concordance(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Fraction of ground-truth positive DEGs with matching signed DE effect direction."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    t_eff = effect_values(gt)
    p_eff = effect_values(prediction)
    if padj is None:
        w_t = np.where(t_eff != 0.0, w_t, 0.0)
    m = float(w_t.sum())
    if m == 0.0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    return float(np.dot(w_t, (np.sign(t_eff) == np.sign(p_eff)).astype(float)) / m)


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_spearman(
    gt,
    prediction,
    ctx,
    *,
    degs_only: bool = False,
    padj: float | None = 0.05,
    top_k: int | None = None,
    rank_by: str = "significance",
):
    """Spearman rank correlation between signed ground-truth and predicted DE effect sizes.

    Correlates ``effect_size`` (``mean_target - mean_reference``, falling back to ``statistic``
    when unset). Pass ``degs_only=True`` (with optional ``padj`` / ``top_k`` / ``rank_by``) to
    correlate over ground-truth positive DEGs only while keeping ``Protocol.space`` as the gene
    universe.
    """
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    t_eff = effect_values(gt)
    if t_eff.size == 0:
        return MetricOutcome(float("nan"), "empty_gene_space")
    p_eff = effect_values(prediction)
    if degs_only:
        w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
        if isinstance(w_t, MetricOutcome):
            return w_t
        use = w_t > 0.0
        if not use.any():
            return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
        t_eff = t_eff[use]
        p_eff = p_eff[use]
    if np.ptp(t_eff) == 0:
        return MetricOutcome(float("nan"), "constant_ground_truth_de_statistic")
    if np.ptp(p_eff) == 0:
        return 0.0
    result: Any = spearmanr(t_eff, p_eff)
    return float(result.statistic)


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_recall(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Recall (true-positive rate) of predicted positive DEGs against ground-truth positive DEGs."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    m = float(w_t.sum())
    if m == 0.0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    w_p = _de_pred_weights(prediction, padj=padj, top_k=top_k, rank_by=rank_by)
    return float(np.dot(w_t, w_p) / m)


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_precision(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Precision of predicted positive DEGs against ground-truth positive DEGs."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    if float(w_t.sum()) == 0.0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    w_p = _de_pred_weights(prediction, padj=padj, top_k=top_k, rank_by=rank_by)
    predicted = float(w_p.sum())
    if predicted == 0.0:
        return 0.0
    return float(np.dot(w_t, w_p) / predicted)


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_f1(gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"):
    """Binary F1 score of predicted positive DEGs against ground-truth positive DEGs."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    if float(w_t.sum()) == 0.0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    w_p = _de_pred_weights(prediction, padj=padj, top_k=top_k, rank_by=rank_by)
    return _soft_binary_f1(w_t, w_p)


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_macro_f1(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Macro-averaged F1 across positive and negative DEG classes."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    m = round(float(w_t.sum()))
    if m == 0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    if m == w_t.size:
        return MetricOutcome(float("nan"), "single_ground_truth_class")
    w_p = _de_pred_weights(prediction, padj=padj, top_k=top_k, rank_by=rank_by)
    return (_soft_binary_f1(w_t, w_p, positive=True) + _soft_binary_f1(w_t, w_p, positive=False)) / 2.0


@_metric("de", "higher", 1.0)
@_doc(params=_DE)
def de_jaccard(
    gt, prediction, ctx, *, padj: float | None = 0.05, top_k: int | None = None, rank_by: str = "significance"
):
    """Jaccard similarity between ground-truth and predicted positive DEG sets."""
    invalid = _de_check_finite(gt, prediction)
    if invalid is not None:
        return invalid
    w_t = _de_truth_weights(gt, padj=padj, top_k=top_k, rank_by=rank_by)
    if isinstance(w_t, MetricOutcome):
        return w_t
    m = round(float(w_t.sum()))
    if m == 0:
        return MetricOutcome(float("nan"), "no_ground_truth_positive_degs")
    w_p = _de_pred_weights(prediction, padj=padj, top_k=top_k, rank_by=rank_by)
    strict_t = w_t == 1.0
    tied_t = (w_t > 0.0) & (w_t < 1.0)
    strict_p = w_p == 1.0
    tied_p = (w_p > 0.0) & (w_p < 1.0)
    b_p = int(tied_p.sum())
    r_p = round(float(w_p[tied_p].sum()))
    k_eff = int(strict_p.sum()) + r_p
    base_a = int(np.logical_and(strict_t, strict_p).sum())
    base_b = int(np.logical_and(strict_t, tied_p).sum())
    if not tied_t.any():
        return _expected_jaccard_one_side(m, k_eff, b_p, r_p, base_a, base_b)
    from scipy.stats import hypergeom

    b_t = int(tied_t.sum())
    r_t = round(float(w_t[tied_t].sum()))
    c_a = int(np.logical_and(tied_t, strict_p).sum())
    c_b = int(np.logical_and(tied_t, tied_p).sum())
    total = 0.0
    for u in range(max(0, r_t - (b_t - c_a)), min(r_t, c_a) + 1):
        pu = float(hypergeom.pmf(u, b_t, c_a, r_t))
        rem_n = b_t - c_a
        rem_r = r_t - u
        for v in range(max(0, rem_r - (rem_n - c_b)), min(rem_r, c_b) + 1):
            pv = float(hypergeom.pmf(v, rem_n, c_b, rem_r))
            total += pu * pv * _expected_jaccard_one_side(m, k_eff, b_p, r_p, base_a + u, base_b + v)
    return total
