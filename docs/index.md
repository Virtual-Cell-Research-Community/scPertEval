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
interface** and as a **native Python API**.

It is introduced in [*Towards Principled Evaluation of Single-Cell Perturbation Prediction
Models*](https://doi.org/10.64898/2026.07.23.740433) {cite}`Schafer_2026` by Philipp S. L.
Schäfer, Kendall A. Reid, Zach Boldyga, Ekin D. Aksu, Hugo Hakem, and Julio Saez-Rodriguez
(reproducibility workflows at
[scPertEval-reproducibility](https://github.com/Virtual-Cell-Research-Community/scPertEval-reproducibility);
curated literature catalog at the
[Perturbation Evaluation Atlas](https://saezlab.github.io/PerturbationEvaluationAtlas/)) —
please cite it if you use this package.

Evaluating predictions across a dataset's perturbations reduces to a single question: how
different is one group of cells from another? To answer this, an **evaluation protocol** is
defined: a specific formulation of a metric, along with some representation of the
perturbation data fed to the metric. However, there are a multitude of possibilities — many
already reflected in the literature — and it can be challenging to compare and contrast
protocols across the field and ultimately choose the right approach for a given dataset and
problem space.

scPertEval renders each protocol as a short, readable building block to run, read, reuse,
and contribute back — a place for collaboration and alignment in the field. The same catalog
of protocols backs three commands:

- **`score`** — score a model's predictions against ground truth, one metric value per
  perturbation (see [Scoring predictions](user-guide/scoring.md)).
- **`calibrate`** — calibrate a protocol against built-in positive/negative controls, reporting
  the **Dynamic Range Fraction (DRF)** and **Bound Discrimination Score (BDS)** — how well it
  separates real signal from an uninformative baseline (see [Calibration](user-guide/calibration.md)).
- **`de`** — export per-gene differential expression to HDF5.

## Quick start

Install from PyPI, fetch a compact public Perturb-seq screen from
[scPerturb on Zenodo](https://zenodo.org/records/13350497) (50 MB; no cloud account required),
log-normalize counts, and calibrate protocols:

```bash
pip install scperteval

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

scperteval calibrate data/papalexi2021.h5ad \
  -p pearson_ctrl,mse,wmse_exp2,energy_distance_pca_k=50,de_overlap_k=50 \
  --de-method t-test
```

Or run the same protocol directly in memory via the [Python API](user-guide/python-api.md):

```python
import scperteval as sp

prep = sp.prepare("data/papalexi2021.h5ad", "pearson_ctrl")
result = sp.calibrate(prep, "pearson_ctrl", de_method="t-test")
result.aggregate  # {'mean': 0.488, 'median': 0.414}
```

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} {octicon}`desktop-download;1em;` Installation
:link: installation
:link-type: doc
Get scPertEval installed and set up your development environment.
:::

:::{grid-item-card} {octicon}`book;1em;` User guide
:link: user-guide/index
:link-type: doc
Learn how to run protocols, interpret scores, and explore the building blocks.
:::

:::{grid-item-card} {octicon}`mortar-board;1em;` Tutorials
:link: tutorials
:link-type: doc
Step-by-step notebooks: CLI walkthrough, Python API, and extending the tool.
:::

:::{grid-item-card} {octicon}`code-square;1em;` API reference
:link: api
:link-type: doc
Full reference for the Python API.
:::

:::{grid-item-card} {octicon}`mark-github;1em;` GitHub
:link: https://github.com/Virtual-Cell-Research-Community/scPertEval
:link-type: url
Browse the source code, open issues, or contribute a pull request.
:::

::::

## Citation

If you use scPertEval, please cite {cite}`Schafer_2026`.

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
<!-- Codecov badge intentionally omitted until the repo is activated in the Codecov org. -->

```{toctree}
:hidden: true
:maxdepth: 2

installation.md
user-guide/index
tutorials.md
api.md
changelog.md
Contributing <contributing.md>
references.md
```
