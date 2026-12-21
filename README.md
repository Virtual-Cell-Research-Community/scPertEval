<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Virtual-Cell-Research-Community/scPertEval/main/docs/_static/logo/scPertEval-dark-logo.svg">
  <img alt="scPertEval" src="https://raw.githubusercontent.com/Virtual-Cell-Research-Community/scPertEval/main/docs/_static/logo/scPertEval-logo.svg" width="400">
</picture>

# scPertEval — Evaluation Protocols for Perturbation Sequencing

[![Paper][paper-badge]][paper-link]
[![Stars][stars-badge]][stars-link]
[![PyPI][pypi-badge]][pypi-link]
[![PyPI Downloads][pepy-badge]][pepy-link]
[![Docs][docs-badge]][docs-link]
[![Lint][lint-badge]][lint-link]
[![Test][test-badge]][test-link]
[![Build][build-badge]][build-link]

scPertEval is a toolkit for **experimenting with and sharing reference implementations of
evaluation protocols** in single-cell perturbation studies, usable both as a **command-line
interface** and as a **native Python API**. The same catalog of protocols backs three actions:
**`score`** (score a model's predictions against ground truth), **`calibrate`** (calibrate a
protocol against empirical positive/negative controls per perturbation, reporting the **Dynamic
Range Fraction (DRF)** and **Bound Discrimination Score (BDS)**), and **`de`** (export per-gene
differential expression).

scPertEval is introduced in **[Towards Principled Evaluation of Single-Cell Perturbation
Prediction Models][paper-link]**, where we develop a taxonomy of evaluation protocols —
decomposing them into representation, metric, cross-perturbation evaluation, and score
transformation and reporting — and use this package to evaluate ranking sensitivity and
protocol behavior across five public perturbation datasets (reproducibility workflows at
[scPertEval-reproducibility](https://github.com/Virtual-Cell-Research-Community/scPertEval-reproducibility);
curated literature catalog at the
[Perturbation Evaluation Atlas](https://saezlab.github.io/PerturbationEvaluationAtlas/)).

> Schäfer, P. S. L., Reid, K. A., Boldyga, Z., Aksu, E. D., Hakem, H., & Saez-Rodriguez, J.
> (2026). *Towards Principled Evaluation of Single-Cell Perturbation Prediction Models*.
> bioRxiv. <https://doi.org/10.64898/2026.07.23.740433>

If you use scPertEval in your work, please cite that paper (see [CITATION.cff](CITATION.cff)).

**→ Full documentation at <https://scperteval.readthedocs.io/>**

## System requirements

- **Operating system:** OS-independent (tested on Linux and macOS).
- **Python:** `>= 3.11` (3.11–3.14).
- **Core dependencies:** `anndata>=0.12.7`, `h5py>=3.11`, `illico>=0.6`, `numpy>=2`,
  `pandas>=2.2.2`, `scanpy>=1.10`, `scikit-learn>=1.5`, `scipy>=1.13`, `threadpoolctl>=3.1`.
- **Optional (`[sinkhorn]` extra):** `geomloss>=0.2.6`, `torch>=2.4`.
- **Hardware:** A standard desktop CPU is sufficient for core protocols and the demo below;
  a multi-core CPU or GPU (for Sinkhorn optimal-transport protocols) is recommended for
  genome-scale screens.

## Install

```bash
pip install scperteval
```

Or from this repo:

```bash
pip install "scperteval @ git+https://github.com/Virtual-Cell-Research-Community/scPertEval.git"
```

Typical installation time on a standard desktop computer is under 1 minute (1–3 minutes with the
optional `sinkhorn` extra). The Sinkhorn / optimal-transport metrics (the `sinkhorn_w2_*`
protocols) need PyTorch and [GeomLoss](https://www.kernel-operations.io/geomloss/), which are
optional to keep the base install light. Enable them with the `sinkhorn` extra:

```bash
pip install "scperteval[sinkhorn]"
```

## Quick start

Download a compact public Perturb-seq screen from
[scPerturb on Zenodo](https://zenodo.org/records/13350497)
(`PapalexiSatija2021_eccite_arrayed_RNA.h5ad`, 50 MB; 8,984 cells including 2,009 controls and
9 perturbations with at least 30 cells; no cloud account required) and log-normalize counts
(`~1–2 s`):

```bash
mkdir -p data
curl -L -o data/papalexi2021_raw.h5ad \
  "https://zenodo.org/records/13350497/files/PapalexiSatija2021_eccite_arrayed_RNA.h5ad?download=1"

python -c '
import scanpy as sc
adata = sc.read_h5ad("data/papalexi2021_raw.h5ad")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.write_h5ad("data/papalexi2021.h5ad")
'
```

From the command line — calibrate five representative protocols across centroid, DE-weighted,
distributional, and DE families (`~15 s` on a standard laptop CPU; `-p all` runs all 36 core
protocols in `~25 s`, or all 38 with `[sinkhorn]` in `~1 min`):

```bash
# calibrate protocols against built-in controls (DRF/BDS)
scperteval calibrate data/papalexi2021.h5ad \
  -p pearson_ctrl,mse,wmse_exp2,energy_distance_pca_k=50,de_overlap_k=50 \
  --de-method t-test

# list available building blocks (also: de-methods | spaces | sources | calibrators)
scperteval list protocols
```

Expected summary output from the `calibrate` command above (a per-perturbation CSV is also
written to `results/`; harmless leave-one-out pool-share warnings appear because this compact
demo contains 9 evaluated perturbations):

```text
papalexi2021 · t-test · subsample=8192 · seed=42 · calibrator=drf

protocol                   representation space     +/- controls                           mean    median
---------------------------------------------------------------------------------------------------------
pearson_ctrl               centroid       full      +interpolated/-all_perturbed_mean     0.488     0.414
mse                        centroid       full      +interpolated/-all_perturbed_mean     0.542     0.549
wmse_exp2                  centroid       full      +interpolated/-all_perturbed_mean     0.829     0.876
energy_distance_pca_k=50   population     pca_50    +tech_dup/-all_perturbed              0.994     1.000
de_overlap_k=50            de             full      +tech_dup/-all_perturbed              0.281     0.190
```

To score a model's predicted AnnData against ground truth (see
[Scoring predictions](https://scperteval.readthedocs.io/en/latest/user-guide/scoring.html)):

```bash
scperteval score data/papalexi2021.h5ad predictions.h5ad -p pearson_ctrl,mse
```

Or from Python — the same protocols, returning results in memory (`~4 s`; see the
[Python API guide](https://scperteval.readthedocs.io/en/latest/user-guide/python-api.html)):

```python
import scperteval as sp

prep = sp.prepare("data/papalexi2021.h5ad", "pearson_ctrl")  # read + index once, reusable
result = sp.calibrate(prep, "pearson_ctrl", de_method="t-test")
result.aggregate  # {'mean': 0.488, 'median': 0.414} — calibrated DRF summary
result.per_perturbation  # the per-perturbation detail table (9 perturbations)
```

For an instant synthetic walkthrough (zero downloads, runnable in Colab), see the
[CLI walkthrough](https://scperteval.readthedocs.io/en/latest/notebooks/01_cli_walkthrough.html).
For preparing additional Zenodo screens (`adamson16`, `wessels23`, `replogle22k562`) or
downloading pre-trimmed benchmark files from the Requester Pays Google Cloud Storage bucket
(`gs://scperteval/processed/`), see
[Preparing a dataset](https://scperteval.readthedocs.io/en/latest/notebooks/02_preparing_a_dataset.html)
and [Datasets](https://scperteval.readthedocs.io/en/latest/user-guide/datasets.html).

---

## Citation

If you use scPertEval, please cite the paper it accompanies:

```bibtex
@article{Schafer_2026_scPertEval,
  author  = {Sch{\"a}fer, Philipp S. L. and Reid, Kendall A. and Boldyga, Zach and
             Aksu, Ekin D. and Hakem, Hugo and Saez-Rodriguez, Julio},
  title   = {Towards Principled Evaluation of Single-Cell Perturbation Prediction Models},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.07.23.740433},
}
```

## Authors

scPertEval originates with the authors of that paper — Philipp S. L. Schäfer, Kendall A. Reid,
Zach Boldyga, Ekin D. Aksu, Hugo Hakem, and Julio Saez-Rodriguez — and is maintained as a
community project under the [Virtual Cell Research Community][homepage-link].

**Contributing:** see [CONTRIBUTORS.md](CONTRIBUTORS.md).

[paper-badge]: https://img.shields.io/badge/paper-bioRxiv-b31b1b.svg
[paper-link]: https://doi.org/10.64898/2026.07.23.740433
[stars-badge]: https://img.shields.io/github/stars/Virtual-Cell-Research-Community/scPertEval?style=flat&logo=GitHub&color=yellow
[stars-link]: https://github.com/Virtual-Cell-Research-Community/scPertEval/stargazers
[pypi-badge]: https://img.shields.io/pypi/v/scperteval.svg
[pypi-link]: https://pypi.org/project/scperteval
[pepy-badge]: https://static.pepy.tech/badge/scperteval
[pepy-link]: https://pepy.tech/project/scperteval
[docs-badge]: https://readthedocs.org/projects/scperteval/badge/?version=latest
[docs-link]: https://scperteval.readthedocs.io/
[lint-badge]: https://github.com/Virtual-Cell-Research-Community/scPertEval/actions/workflows/lint.yaml/badge.svg
[lint-link]: https://github.com/Virtual-Cell-Research-Community/scPertEval/actions/workflows/lint.yaml
[test-badge]: https://github.com/Virtual-Cell-Research-Community/scPertEval/actions/workflows/test.yaml/badge.svg
[test-link]: https://github.com/Virtual-Cell-Research-Community/scPertEval/actions/workflows/test.yaml
[build-badge]: https://github.com/Virtual-Cell-Research-Community/scPertEval/actions/workflows/build.yaml/badge.svg
[build-link]: https://github.com/Virtual-Cell-Research-Community/scPertEval/actions/workflows/build.yaml
<!-- Codecov badge intentionally omitted until the repo is activated in the Codecov org --
     it renders "unknown" otherwise. See the upload step in .github/workflows/test.yaml.
[codecov-badge]: https://codecov.io/gh/Virtual-Cell-Research-Community/scPertEval/branch/main/graph/badge.svg
[codecov-link]: https://codecov.io/gh/Virtual-Cell-Research-Community/scPertEval
-->

[homepage-link]: https://github.com/Virtual-Cell-Research-Community
