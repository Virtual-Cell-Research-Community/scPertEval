"""Differential-expression backends sharing one :class:`~scperteval.types.PerturbationDEResult` interface.

Each backend maps ``(target_cells, reference_cells) → PerturbationDEResult``. Three backends are
registered in :data:`DE_METHODS`:

- ``"t-test"`` — Welch's t-test, default and fastest (:func:`de_ttest`).
- ``"t-test_overestim_var"`` — :func:`scanpy.tl.rank_genes_groups`'s conservative variant
  (:func:`de_ttest_overestim`).
- ``"MWU"`` — Mann-Whitney U via illico; statistic is Cliff's delta (:func:`de_mwu`).

The t-test family is factored through :func:`ttest_from_moments` so the
runner can cache a shared reference's moments and reuse them cheaply across perturbations.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy import stats

from ..registry import Registry
from ..types import PerturbationDEResult

DE_METHODS = Registry("de-method")
"""Registry of DE backends; keys are the ``--de-method`` names.

Use :meth:`~scperteval.registry.Registry.register` to add a custom backend::

    from scperteval.blocks.de import DE_METHODS, bh
    from scperteval.types import PerturbationDEResult

    @DE_METHODS.register("my_test", description="My custom DE test")
    def de_my_test(target, reference):
        statistic = ...   # per-gene statistic, shape (G,)
        pvalue = ...      # per-gene raw p-values, shape (G,)
        return PerturbationDEResult(statistic=statistic, pvalue=pvalue, pvalue_adj=bh(pvalue))

Then ``--de-method my_test`` routes every DE-dependent unit through it.

**Opting into the moment cache.** A method whose statistic is a function of per-gene
moments (mean, sample variance, cell count) can declare a ``from_moments`` capability to
reuse :class:`~scperteval.context.Context`'s shared moment cache — the same optimisation
that makes ``t-test`` fast (a source's moments are computed once and the all-perturbed
reference's are served leave-one-out). Register a second callable with the signature
``(mean_t, var_t, n_t, mean_r, var_r, n_r) -> PerturbationDEResult``::

    @DE_METHODS.register("my_moment_test", description="...", from_moments=my_from_moments)
    def de_my_moment_test(target, reference):
        return my_from_moments(*_moments(target), *_moments(reference))

When a method provides ``from_moments`` the context dispatches through it (reading cached
moments); otherwise it calls the registered cells-based function. The registered function
stays the single source of truth — no method is privileged by name.
"""


def _moments(X):
    r"""Per-gene mean, sample variance, and cell count for a cell matrix.

    Sparse- and dense-aware; computes two-pass centered moments in ``float64``
    with Bessel's correction (and exact ``0.0`` variance on constant columns)
    so ``float32`` inputs and constant non-zero profiles never suffer
    ``E[X^2] - E[X]^2`` catastrophic cancellation.

    Parameters
    ----------
    X : array-like, shape ``(n, G)``
        Cell matrix (sparse or dense).

    Returns
    -------
    mean : numpy.ndarray, shape ``(G,)``
        Per-gene ``float64`` sample mean.
    variance : numpy.ndarray, shape ``(G,)``
        Per-gene ``float64`` sample variance (floored at 0).
    n : int
        Number of cells.
    """
    if sp.issparse(X):
        n, g = X.shape
        if n == 0:
            return np.full(g, np.nan, dtype=np.float64), np.full(g, np.nan, dtype=np.float64), 0
        Xr = X if isinstance(X, (sp.csr_matrix, sp.csr_array)) else X.tocsr()
        if not Xr.has_canonical_format:
            Xr = Xr.copy()
            Xr.sum_duplicates()
        if n == 1:
            m = np.zeros(g, dtype=np.float64)
            m[Xr.indices] = Xr.data.astype(np.float64, copy=False)
            return m + 0.0, np.zeros(g, dtype=np.float64), 1
        cols = Xr.indices
        data = Xr.data.astype(np.float64, copy=False)
        nnz_col = np.bincount(cols, minlength=g)
        m = np.bincount(cols, weights=data, minlength=g) / n
        if (nnz_col == n).any():
            first_val = np.zeros(g, dtype=np.float64)
            r0 = slice(Xr.indptr[0], Xr.indptr[1])
            first_val[cols[r0]] = data[r0]
            mismatch = np.bincount(cols, weights=(data != first_val[cols]), minlength=g)
            const_nz = (nnz_col == n) & (mismatch == 0)
            m[const_nz] = first_val[const_nz]
        else:
            const_nz = None
        diff = data - m[cols]
        zero_ss = np.where(nnz_col < n, (n - nnz_col) * (m * m), 0.0)
        v = (np.bincount(cols, weights=diff * diff, minlength=g) + zero_ss) / (n - 1)
        if const_nz is not None:
            v[const_nz] = 0.0
        return m + 0.0, np.maximum(v, 0.0), n

    X64 = np.asarray(X, dtype=np.float64)
    n, g = X64.shape
    if n == 0:
        return np.full(g, np.nan, dtype=np.float64), np.full(g, np.nan, dtype=np.float64), 0
    if n == 1:
        return X64.reshape(g).copy() + 0.0, np.zeros(g, dtype=np.float64), 1
    m = X64.mean(axis=0)
    const = X64.min(axis=0) == X64.max(axis=0)
    if const.any():
        m = m.copy()
        m[const] = X64[0, const]
    diff = X64 - m
    v = np.einsum("ij,ij->j", diff, diff) / (n - 1)
    if const.any():
        v[const] = 0.0
    return m + 0.0, np.maximum(v, 0.0), n


def mejia_weights(score: np.ndarray, exp: float = 2.0) -> np.ndarray:
    r"""Per-gene DEG weights behind the weighted metrics :cite:p:`Mejia_2025`.

    Min-max normalises ``|score|`` across genes to ``[0, 1]`` (each gene's share of the
    strongest observed effect size), raises it to ``exp``, then normalises the result to a
    probability distribution over genes:

    .. math::

        w_g \propto \left(\frac{|s_g| - \min_{g'} |s_{g'}|}{\max_{g'} |s_{g'}| - \min_{g'} |s_{g'}|}\right)^{\text{exp}},
        \qquad \sum_g w_g = 1

    where :math:`s_g` is the gene's DE statistic. Falls back to uniform weights when there is
    no spread to normalise against (every finite ``|score|`` equal), so weighted metrics stay
    well-defined.

    Parameters
    ----------
    score : numpy.ndarray
        Per-gene DE statistic (e.g. a t-statistic), shape ``(G,)``. May be signed; only the
        magnitude matters.
    exp : float
        Exponent applied to the min-max normalised effect sizes (default 2.0).

    Returns
    -------
    numpy.ndarray
        Non-negative weights summing to 1, same shape as ``score``. ``NaN`` scores (e.g. a
        zero-variance gene's t-statistic) contribute ``0``; an all-non-finite input yields
        all-zero weights.
    """
    s = np.abs(score)
    finite = np.isfinite(s)
    if not finite.any():
        return np.zeros_like(s)
    lo, hi = s[finite].min(), s[finite].max()
    weights = np.nan_to_num((s - lo) / (hi - lo) if hi > lo else np.zeros_like(s), nan=0.0)
    w = weights**exp
    total = w.sum()
    return w / total if total > 0 else np.full(w.size, 1.0 / w.size)


def bh(pvalue: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values for FDR control :cite:p:`Vollenweider_2026`.

    Applied gene-wise inside each DE method to control the false discovery rate
    across genes. The same procedure is used across perturbations to summarise
    the overall sensitivity of a metric — see :cite:t:`Vollenweider_2026`.

    Parameters
    ----------
    pvalue : numpy.ndarray
        Array of raw p-values; non-finite values are carried through as ``nan``.

    Returns
    -------
    numpy.ndarray
        BH-adjusted p-values clipped to [0, 1]; same shape as ``pvalue``.
    """
    p = np.asarray(pvalue, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    idx = np.where(np.isfinite(p))[0]
    if idx.size == 0:
        return out
    order = idx[np.argsort(p[idx])]
    adj = p[order] * idx.size / np.arange(1, idx.size + 1)
    out[order] = np.clip(np.minimum.accumulate(adj[::-1])[::-1], 0.0, 1.0)
    return out


def effect_values(result) -> np.ndarray:
    """Signed per-gene effect size (``mean_target - mean_reference``), falling back to ``statistic`` when unset."""
    eff = getattr(result, "effect_size", None)
    return np.asarray(result.statistic if eff is None else eff, dtype=np.float64)


def ttest_from_moments(mt, vt, nt, mr, vr, nr) -> PerturbationDEResult:
    """Welch's t-test from pre-computed per-gene moments (:func:`scanpy.tl.rank_genes_groups`'s convention).

    Accepts moments directly so the context can cache the reference's moments
    once and combine them cheaply for every perturbation. The ``statistic`` field
    of the returned :class:`~scperteval.types.PerturbationDEResult` is the t-statistic,
    while ``effect_size`` stores the mean difference ``mt - mr`` (LFC on log1p data).

    Parameters
    ----------
    mt : numpy.ndarray, shape ``(G,)``
        Target per-gene means.
    vt : numpy.ndarray, shape ``(G,)``
        Target per-gene sample variances.
    nt : int
        Number of target cells.
    mr : numpy.ndarray, shape ``(G,)``
        Reference per-gene means.
    vr : numpy.ndarray, shape ``(G,)``
        Reference per-gene sample variances.
    nr : int
        Number of reference cells.

    Returns
    -------
    ~scperteval.types.PerturbationDEResult
        ``statistic`` is the Welch t-statistic, ``effect_size`` is ``mt - mr``, and ``pvalue_adj`` is BH-adjusted.
    """
    mt = np.asarray(mt, dtype=np.float64)
    vt = np.asarray(vt, dtype=np.float64)
    mr = np.asarray(mr, dtype=np.float64)
    vr = np.asarray(vr, dtype=np.float64)
    effect = mt - mr
    st = vt / nt
    sr = vr / nr
    se2 = st + sr
    valid = np.isfinite(se2) & (se2 > 0.0)
    se2_safe = np.where(valid, se2, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_t = effect / np.sqrt(se2_safe)
        at = st / se2_safe
        ar = sr / se2_safe
        denom = at * at / max(nt - 1, 1) + ar * ar / max(nr - 1, 1)
        raw_df = 1.0 / denom
    # Zero standard error (both populations constant) has no studentized dispersion estimate:
    # return t = 0, p = 1 deterministically rather than dividing by zero or ULP noise.
    t = np.where(valid, np.nan_to_num(raw_t, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    df = np.where(valid & np.isfinite(raw_df) & (raw_df > 0.0), raw_df, 1.0)
    pval = np.where(valid, np.nan_to_num(2.0 * stats.t.sf(np.abs(t), df), nan=1.0), 1.0)
    return PerturbationDEResult(statistic=t, pvalue=pval, pvalue_adj=bh(pval), effect_size=effect)


@DE_METHODS.register(
    "t-test",
    description="Welch's t-test (default) — moment-based and fast",
    from_moments=ttest_from_moments,
)
def de_ttest(target, reference) -> PerturbationDEResult:
    """Welch's t-test between target and reference cell matrices.

    Registered with a ``from_moments`` capability (:func:`ttest_from_moments`), so the
    per-run :class:`~scperteval.context.Context` computes it from cached per-gene moments
    instead of re-densifying cells for every comparison — see :data:`DE_METHODS`.
    """
    return ttest_from_moments(*_moments(target), *_moments(reference))


@DE_METHODS.register(
    "t-test_overestim_var",
    description="scanpy's conservative t-test variant; reference variance scaled by the "
    "target's cell count (selectable backend; not used by any current protocol)",
)
def de_ttest_overestim(target, reference) -> PerturbationDEResult:
    """:func:`scanpy.tl.rank_genes_groups` with ``method='t-test_overestim_var'``.

    Identical to Welch's t-test except the reference group's cell count is replaced by the
    target's, which inflates the reference standard-error term ("overestimating" its variance
    for small target groups) and yields a more conservative statistic. Selectable as a DE
    backend (``--de-method``/``--methods``); no current protocol uses it.
    """
    mt, vt, nt = _moments(target)
    mr, vr, _nr = _moments(reference)
    return ttest_from_moments(mt, vt, nt, mr, vr, nt)


@DE_METHODS.register("MWU", description="Mann-Whitney U / Cliff's delta effect size (via illico)")
def de_mwu(target, reference) -> PerturbationDEResult:
    """Mann-Whitney U via illico (one-vs-reference); statistic = Cliff's delta.

    illico tests labelled groups in an AnnData against a reference group and
    returns a (group, gene) frame with raw ``p_value`` + U ``statistic``; we read
    the target group, map U to Cliff's delta in [-1, 1], and BH-adjust here.
    """
    import anndata as ad
    from illico import asymptotic_wilcoxon

    Xt = target.toarray() if sp.issparse(target) else np.asarray(target)
    Xr = reference.toarray() if sp.issparse(reference) else np.asarray(reference)
    nt, nr, ng = Xt.shape[0], Xr.shape[0], Xt.shape[1]
    genes = [str(i) for i in range(ng)]
    adata = ad.AnnData(np.vstack([Xt, Xr]).astype(np.float64))
    adata.var_names = genes
    adata.obs["_g"] = ["target"] * nt + ["reference"] * nr
    df = asymptotic_wilcoxon(
        adata,
        is_log1p=True,
        group_keys="_g",
        reference="reference",
        n_threads=1,
        alternative="two-sided",
        use_continuity=True,
        tie_correct=True,
        return_as_scanpy=False,
    )
    sub = df.xs("target", level=0).reindex(genes)  # pyright: ignore[reportAttributeAccessIssue]
    u = sub["statistic"].to_numpy(dtype=np.float64)
    pval = np.nan_to_num(sub["p_value"].to_numpy(dtype=np.float64), nan=1.0)
    cliff = 2.0 * u / (nt * nr) - 1.0
    effect = (
        Xt.mean(0, dtype=np.float64) - Xr.mean(0, dtype=np.float64)
        if nt > 0 and nr > 0
        else np.full(ng, np.nan, dtype=np.float64)
    )
    return PerturbationDEResult(
        statistic=cliff,
        pvalue=pval,
        pvalue_adj=bh(pval),
        effect_size=effect,
        extra={"u": u},
    )
