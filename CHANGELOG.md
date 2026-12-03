# Changelog

## Unreleased

### Added

- Configurable `target`, `reference`, and `perturbations` options for `scperteval.de()` and
  `scperteval de` (`--target`, `--reference`, `--perturbations-file`), validating against
  cell-providing `SOURCES` and recording `target`, `reference`, `subsample`, and `seed` as HDF5
  root attributes (based on #38 by @psl-schaefer).
- Concrete `Protocol` objects accepted directly in `prepare()`, `calibrate()`, `score()`, and
  `truth_availability()` without registering them in the curated CLI catalog (based on #39 by
  @psl-schaefer).
- `truth_availability()` for auditing ground-truth-defined `(protocol, perturbation)` units before
  loading predictions (with configurable `truth="gt_all_cells"`).
- `MetricOutcome` and an `undefined_reason` column in per-perturbation tables.
- Six centroid scalar metrics in `scperteval.protocols.metrics`: `mae`, `spearman`, `cosine`,
  `squared_pearson`, `explained_variance`, and `clipped_r2`.
- First-class composable `FeatureSpace` objects in `scperteval.blocks.spaces` (`full()`, `hvg()`,
  `heg()`, `top()`, multi-knob `degs()`, `perturbed_genes()`, `own_target()`, `pca()`), supporting
  `|` / `&` / `-` set composition and `transform.on(subset)` without mutating the global `SPACES`
  registry (building on #39 by @psl-schaefer).
- `target_key` option on `prepare()` / `RunConfig` for resolving target genes from an `adata.obs`
  column.
- Pure DE-recovery metrics in `scperteval.protocols.metrics`: `de_f1`, `de_macro_f1`, `de_jaccard`,
  `de_precision`, `de_recall`, `de_direction_concordance`, `de_spearman`, and
  `de_overlap_at_truth_size`.
- Lazy top-level re-exports on `scperteval` for core experimentation entities: `Protocol`,
  `MetricOutcome`, `PROTOCOLS`, `spaces`, and `metrics`.

### Changed

- Built-in metrics in `scperteval.protocols.metrics` now declare their full
  `(representation, scope, better, perfect)` contract: `Protocol` infers all four automatically
  (unwrapping `functools.partial`), enforces `representation`/`scope` against contradictions,
  rejects wrong-representation fields (`centering` on non-centroid, `reference`/`neg_reference` on
  non-DE), and warns when a DE protocol's `space` uses a different `reference` than
  `Protocol.reference`.
- Custom `Protocol` calibration now resolves non-degenerate generic negative defaults (`control_mean`
  when `centering="all_perturbed_mean"`, `global_mean` for dataset-scope centroids, and hybrid
  `neg_reference="control"` for DE protocols testing `all_perturbed` vs `all_perturbed`) and fails
  fast on explicit self-canceling controls.
- `weighted_mse`, `weighted_pearson`, and `weighted_r2` now align their DE weights to any
  `SubsetSpace` (e.g. `hvg(2000)` or `full() - own_target()`) and accept an optional `reference`
  argument.
- `de_auprc`, `de_macro_f1`, and `de_overlap_at_truth_size` now return `NaN` with
  `undefined_reason="single_ground_truth_class"` when every gene in the universe is positive
  (matching `de_auroc`).

- Sample datasets in `gs://scperteval` now use Google Cloud Storage Requester Pays and require a
  Google account and a billing-enabled Google Cloud project. See the
  [download instructions](https://scperteval.readthedocs.io/en/latest/user-guide/datasets.html#downloading).
- `Context._de_view()` now preserves signed `PerturbationDEResult` for both truth and candidate and
  applies `Protocol.space` to restrict the DE evaluation gene universe without altering biological
  DE labels (building on #39 by @psl-schaefer).
- Empty per-perturbation feature spaces raise `UndefinedSpace` (a `ValueError` subclass) that the
  runner records as `NaN` with an `undefined_reason` rather than aborting the run.
- Unified all `de_*` metrics (`de_auprc`, `de_auroc`, `de_overlap`, and the DE-set metrics) on
  `rank_by="significance"` by default (matching `spaces.degs()`), while keeping
  `rank_by="absolute_effect"` explicitly selectable.

### Fixed

- `rank_retrieval()` (and `nir()`) now resolves exact distance ties via analytical mid-ranks rather
  than seeded jitter, scoring tied constant baselines (`global_mean`) at exact `0.5` without
  Monte Carlo or Jensen's-inequality downward bias in `rank` DRF calibration.
- `pearson()` and `weighted_pearson()` now return `0.0` on constant/zero predictions against varying
  ground truth (preventing weak perturbations with `interpolated == all_perturbed_mean` from being
  censored as `NaN` in `pearson_pert*` DRF calibration), and `pearson()`, `spearman()`,
  `squared_pearson()`, `weighted_pearson()`, `r2()`, `clipped_r2()`, `explained_variance()`, and
  `weighted_r2()` return `NaN` cleanly on constant or singleton ground truth.
- `sinkhorn_w2()` now returns `0.0` on identical zero-diameter point-mass populations instead of
  raising `ValueError` inside `geomloss`'s `log(diameter)` schedule, and synchronises first-use
  `SamplesLoss` initialisation across worker threads.
- `de_overlap()`, `de_overlap_at_truth_size()`, and `top_k`-capped predicted DEG set metrics now
  assign `0.0` weight to zero-evidence null genes and share tied boundary ranks analytically so
  scores remain invariant to `adata.var_names` column order.
- `Dataset._index()`, `Dataset.control_mean()`, and `src_interpolated()` now accumulate pseudobulk
  means in `float64` without densifying sparse matrices, eliminating `float32` sum drift across
  large perturbation cohorts.
- `_moments()`, `ttest_from_moments()`, and cached leave-one-out reference moments now compute
  two-pass centered `float64` sample variances (with exact `0.0` variance on constant columns and
  explicit zero-standard-error handling), preventing `E[X^2] - E[X]^2` catastrophic cancellation
  and `float32` ULP roulette on constant non-zero profiles.
- `_de_scores(..., rank_by="significance")` now assigns tie-preserving dense ranks over
  `(pvalue_adj, |statistic|)` rather than breaking ties by gene index, keeping `de_auroc` and
  `de_auprc` invariant to gene column order and yielding exact chance performance on flat
  predictions.
- Undefined (`NaN`) raw metric values now propagate through DRF and BDS as `NaN` with an explicit
  `undefined_reason` instead of being counted as BDS losses (reported and fixed in #39 by
  @psl-schaefer).

### Performance

- One-pass perturbation cell indexing in `Dataset._index()`, cached subsampled control cells in
  `Context`, and per-key single-flight concurrency in `caching._once()` (from #38 by @psl-schaefer).

## 0.2.0

### Added

- 16 protocols reproducing the Miller et al. 2025 and Ahlmann-Eltze et al. 2025 evaluations, on
  five new metrics (`r2`, `l2`, `weighted_pearson`, `weighted_r2`, `nir`) — 38 protocols in total,
  up from 22. Run `scperteval list protocols` for the catalog.
- Four gene-subset spaces: `heg_<k>` (highest-expressed), `hvg_<k>` (most variable),
  `perturbed_genes` (genes a perturbation targets), and `perturbed_and_hvgs`.
- `SPACES.combine_subsets(op, *names, name=...)` builds a space from existing subsets by union,
  intersection, or difference.
- `@cached` and `DatasetScope` in `scperteval.caching`, for computing a dataset-level value once
  per prepared dataset.
- A Model Benchmark tutorial walking through a full evaluation with the package.

### Changed — results may differ

- `pearson_pert`, `pearson_pert_top_k` and `pearson_pert_degs_padj` now score against the mean of
  *all* control cells rather than a capped random subsample, so their values shift slightly from
  v 0.1.0 on datasets holding more than `--subsample` controls.

### Feature spaces — breaking (Python API only; the CLI is unaffected)

Spaces moved to `scperteval.blocks.spaces`, a package whose `catalog.py` holds every space as one
decorated rule — that file is where you add your own. Anyone who wrote or modified a space needs
to update it; running the CLI is unaffected.

- The per-space factories are gone: use `SPACES.instance("top", 50)` in place of `top_space(50)`,
  and likewise for `degs_space` / `pca_space`. `register_de_space` is removed, and `Context.pca(k)`
  becomes `pca_for(ctx, k)` from `scperteval.blocks.spaces.helpers`. See docs.
- A `Protocol` must name a space that exists: `space=SPACES.instance("top", 50)`, not
  `space="top_50"`. See docs.
- Define a space with `@SPACES.subset` or `@SPACES.transform` rather than `@SPACES.register`; add
  a `pert` argument to the signature if it will vary per perturbation. The following signatures are
  all valid:
  `(ctx)`, `(ctx, k)`, `(ctx, pert)`, `(ctx, pert, k)`.
- A space parameter must be a positive number, negative values can have unintended behavior depending
  on space implementation, and are no longer supported.
- A space that selects no genes now raises instead of scoring `nan`.

### Housekeeping

`scperteval list spaces` more accurately reflects the existing spaces and how to use them;
citation and docstring corrections.

## 0.1.0

First release of scPertEval — reference implementations of single-cell perturbation evaluation
protocols, usable from the command line and as a native Python API.

scPertEval accompanies [Schäfer et al. (2026), *Towards Principled Evaluation of Single-Cell
Perturbation Prediction Models*](https://doi.org/10.64898/2026.07.23.740433).

### Features

- **22 evaluation protocols** in one declarative table, spanning three groups: `pseudobulk`
  (Pearson/MSE/weighted-MSE variants over full, top-k and DEG feature spaces, plus
  cross-perturbation retrieval rank), `distributional` (unbiased MMD, energy distance, and
  Sinkhorn W2 over top-k/PCA spaces), and `de` (AUPRC, AUROC, top-k overlap).
- **Three actions over the same catalog** — `calibrate` (score a protocol against empirical
  positive/negative controls per perturbation, reporting DRF or BDS), `score` (score model
  predictions against ground truth), and `de` (export per-gene differential expression).
- **Two calibrators**: Dynamic Range Fraction (DRF) and Bound Discrimination Score (BDS).
- **Native Python API** (`prepare` / `calibrate` / `score` / `de`) that reads and indexes a
  dataset once and reuses it across calls, alongside the `scperteval` CLI.
- **Extension points** for new protocols, metrics, feature spaces, DE methods, control sources,
  and calibrators — each a registered function plus one table row.

### Packaging

- `torch` and `geomloss` are an optional `sinkhorn` extra rather than base dependencies, so
  `pip install scperteval` stays light. Bulk protocol selections (`-p all`, `-p distributional`)
  skip the Sinkhorn protocols with a warning when the extra is absent; naming one explicitly
  raises an error that points at `pip install "scperteval[sinkhorn]"`.
- Ships a `py.typed` marker, so downstream users get the package's type hints.
- The version is derived from the git tag by `hatch-vcs`; see `RELEASE.md`.

### A note on the dependency floors

The lower bounds in `pyproject.toml` are bisected, not guessed — each is the oldest version the
full test suite passes on, and the `floors` CI job reinstalls exactly those pins on every push so
they cannot drift. Both ends of the supported range are verified: the declared floors
(anndata 0.12.7 / numpy 2.0 / pandas 2.2.2 / torch 2.4, Python 3.11) and current releases
(anndata 0.13 / numpy 2.4 / pandas 3.0 / torch 2.13, Python 3.14) both pass, which is why
dependencies are specified as open-ended floors with no upper caps.

What sets the floors, in case someone tries to lower them:

- **`numpy>=2`** is the dominant constraint. Under numpy 1.x, `illico`'s asymptotic-Wilcoxon
  path (the `MWU` DE method) derives its test count as a float and formats it with `:,d`,
  raising `Unknown format code 'd' for object of type 'float'`.
- **`h5py>=3.11`** and **`scikit-learn>=1.5`** follow from that: earlier releases ship numpy-1.x
  ABI wheels and abort at import with `numpy.dtype size changed`.
- **`torch>=2.4`** for the same reason — 2.1–2.3 compute correct results against numpy 2 but
  bury every run in `A module that was compiled using NumPy 1.x` warnings.
- **`anndata>=0.12.7`** — below it the suite cannot write its own h5ad fixtures (anndata refuses
  `pd.arrays.StringArray` without `settings.allow_write_nullable_strings`), and at 0.11.x and
  older it is a genuine runtime break: `illico` reaches for
  `anndata._core.sparse_dataset._CSCDataset`, which does not exist yet.
- **`pandas>=2.2.2`** and **`scipy>=1.13`** are inherited from `illico`'s own requirements;
  anything lower is unsatisfiable. Note `illico` 0.6.0's declared `anndata>=0.10.8` is looser
  than what it actually needs, which is why scPertEval pins these from testing rather than
  relying on the transitive constraint.
