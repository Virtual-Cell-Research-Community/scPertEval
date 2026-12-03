"""Thin wrapper over a preprocessed AnnData with a perturbation column."""

from __future__ import annotations

import zlib

import numpy as np
import scipy.sparse as sp

from .types import RunConfig


def _seed(seed: int, *tags) -> np.random.Generator:
    key = (seed, *(zlib.crc32(str(t).encode()) for t in tags))
    return np.random.default_rng(np.array(key, dtype=np.uint32))


class Dataset:
    """Loads the AnnData, splits each perturbation into halves, and serves cell sets."""

    def __init__(self, adata, cfg: RunConfig):
        # Retain only the prepare-scoped values the dataset needs at runtime — NOT the whole
        # RunConfig. The per-call config lives on the Context; keeping a second RunConfig here
        # (with stale per-call fields like de_method/calibrator) would be an easy mix-up.
        self.adata = adata
        self.seed = cfg.seed  # subsampling reproducibility (see _cap)
        self.control_label = cfg.control_label
        self.target_key = cfg.target_key
        if self.target_key is not None and self.target_key not in adata.obs.columns:
            raise ValueError(f"target_key {self.target_key!r} not found in adata.obs")
        self.var_names = np.asarray(adata.var_names)
        self._gene_positions = {str(g): i for i, g in enumerate(self.var_names)}
        self.pert = np.asarray(adata.obs[cfg.perturbation_key]).astype(str)
        self.control_idx = np.where(self.pert == self.control_label)[0]
        self._index(cfg.min_cells)

    @classmethod
    def load(cls, path: str, cfg: RunConfig) -> Dataset:
        """Load a dataset from a preprocessed ``.h5ad`` path."""
        from .io import read_h5ad

        return cls(read_h5ad(path, "dataset"), cfg)

    def _index(self, min_cells: int):
        rng = np.random.default_rng(self.seed)
        self.indices: dict[str, np.ndarray] = {}
        self.halves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.perturbations: list[str] = []
        means = []
        treated_idx = np.flatnonzero(self.pert != self.control_label)
        perturbations, inverse = np.unique(self.pert[treated_idx], return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        grouped_idx = treated_idx[order]
        offsets = np.concatenate(([0], np.cumsum(np.bincount(inverse, minlength=len(perturbations)))))
        for p, start, stop in zip(perturbations, offsets[:-1], offsets[1:], strict=True):
            idx = grouped_idx[start:stop]
            if len(idx) < min_cells:
                continue
            self.indices[p] = idx
            shuffled = idx.copy()
            rng.shuffle(shuffled)
            h = len(shuffled) // 2
            self.halves[p] = (np.sort(shuffled[:h]), np.sort(shuffled[h:]))
            self.perturbations.append(p)
            means.append(_mean64(self.adata.X[idx]))
        self._mean_matrix = np.vstack(means) if means else np.zeros((0, len(self.var_names)), dtype=np.float64)
        self._pert_row = {p: i for i, p in enumerate(self.perturbations)}
        self._mean_sum = self._mean_matrix.sum(0, dtype=np.float64)

    def cells(self, pert: str, half: str | None = None) -> np.ndarray:
        """Cells for ``pert``: the first/second split half, or all cells when ``half`` is None."""
        if half == "first":
            idx = self.halves[pert][0]
        elif half == "second":
            idx = self.halves[pert][1]
        else:
            idx = self.indices[pert]
        return self.adata.X[idx]

    def control_cells(self, cap: int) -> np.ndarray:
        """A capped subsample of the non-targeting control cells."""
        return self.adata.X[self._cap(self.control_idx, cap, "control")]

    def all_perturbed_indices(self, cap: int) -> np.ndarray:
        """Indices of one all-perturbed subsample (the shared reference sample).

        The "pool" tag is a fixed reproducibility salt for the draw, not a public name.
        """
        return self._cap(np.where(self.pert != self.control_label)[0], cap, "pool")

    def all_perturbed_mean_except(self, pert: str) -> np.ndarray:
        """Mean of all per-perturbation means, excluding ``pert`` (leave-one-out)."""
        k = len(self.perturbations)
        return (self._mean_sum - self._mean_matrix[self._pert_row[pert]]) / max(k - 1, 1)

    def all_perturbed_mean(self) -> np.ndarray:
        """Mean of all per-perturbation means (no target exclusion).

        A single vector shared across perturbations, used as the cross-perturbation ranking
        baseline.
        """
        return self._mean_sum / max(len(self.perturbations), 1)

    def control_mean(self) -> np.ndarray:
        """Pseudobulk centroid of the control cells."""
        return _mean64(self.adata.X[self.control_idx])

    def target_gene_indices(self, pert: str) -> np.ndarray:
        """Indices into ``var_names`` for the gene(s) targeted by ``pert``.

        Reads ``adata.obs[target_key]`` when ``target_key`` was configured, otherwise splits the
        perturbation label on ``"+"``. Tokens not present in ``var_names`` are skipped.
        """
        tokens: set[str] = set()
        if self.target_key is not None:
            rows = self.pert == pert
            for value in self.adata.obs.loc[rows, self.target_key].dropna().astype(str).unique():
                tokens.update(value.split("+"))
        else:
            tokens.update(pert.split("+"))
        return np.array(sorted({self._gene_positions[t] for t in tokens if t in self._gene_positions}), dtype=int)

    def _cap(self, idx: np.ndarray, cap: int, *tags) -> np.ndarray:
        if len(idx) <= cap:
            return np.sort(idx)
        chosen = _seed(self.seed, *tags).choice(idx, size=cap, replace=False)
        return np.sort(chosen)


def _mean64(X) -> np.ndarray:
    """Per-gene float64 mean without densifying sparse matrices."""
    n, g = X.shape
    if n == 0:
        return np.full(g, np.nan, dtype=np.float64)
    if sp.issparse(X):
        Xr = X if isinstance(X, (sp.csr_matrix, sp.csr_array)) else X.tocsr()
        if not Xr.has_canonical_format:
            Xr = Xr.copy()
            Xr.sum_duplicates()
        return np.bincount(Xr.indices, weights=Xr.data.astype(np.float64, copy=False), minlength=g) / n
    X64 = np.asarray(X, dtype=np.float64)
    m = X64.mean(axis=0)
    const = X64.min(axis=0) == X64.max(axis=0)
    if const.any():
        m = m.copy()
        m[const] = X64[0, const]
    return m + 0.0


def to_dense(X) -> np.ndarray:
    """Return ``X`` as a dense array (densifying if sparse)."""
    return X.toarray() if sp.issparse(X) else np.asarray(X)
