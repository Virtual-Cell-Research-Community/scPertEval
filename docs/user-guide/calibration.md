# Calibration

scPertEval assesses each **evaluation protocol** — a representation $\phi$ paired with a
metric $d$ — for its **separability**: can it reliably distinguish a perturbation's true
response from an uninformative baseline?

Let $s(\mathcal{X}, \mathcal{Y}) = d(\phi(\mathcal{X}), \phi(\mathcal{Y}))$ denote the
protocol-induced score, where **smaller values indicate better agreement** (similarity scores
are converted beforehand).

## Controls

For each perturbation $a$, every protocol is evaluated against two empirical controls:

- **Positive control** $s_{\text{pos}}^{(a)}$ — the best realistic score: comparing the
  observed cells against a **technical duplicate** (a held-out replicate); for pseudobulk
  protocols, an **interpolated duplicate** is used for stability.
- **Negative control** $s_{\text{neg}}^{(a)}$ — an uninformative baseline: comparing against
  the **all-perturbed reference excluding $a$** (full mean for pseudobulk; a subsample of
  8 192 cells by default for single-cell distances, configurable with `--subsample`).
Ideally $s_{\text{pos}}^{(a)} < s_{\text{neg}}^{(a)}$.

## Dynamic Range Fraction (DRF)

DRF asks: **how much of the available signal range does the protocol actually recover?**

$$
\operatorname{DRF}(a)
= \frac{s_{\text{neg}}^{(a)} - s_{\text{pos}}^{(a)}}{s_{\text{neg}}^{(a)} - s_{\text{optim}} + \xi}
$$

where $s_{\text{optim}}$ is the protocol's ideal score (0 for distance metrics; set by the
`perfect` field in the protocol spec) and $\xi = 10^{-6}$ is a small stabilising constant.
Finite-sample estimates beyond $s_{\text{optim}}$ (for example, slightly negative unbiased
U-statistic estimates on $\mathrm{MMD}^2$ or energy distance) are clamped at $s_{\text{optim}}$
before forming the ratio rather than dropped, and per-perturbation $\operatorname{DRF}(a)$ is
clipped to $[-1, 1]$ so near-zero denominators cannot dominate the cross-perturbation mean.
The numerator is the recovered gap (how much the positive control beats the negative);
the denominator is the total available dynamic range from baseline down to optimal.

| $\operatorname{DRF}(a)$ | Meaning |
|---|---|
| $= 1$ | positive control achieves the optimal score |
| $= 0$ | positive and negative controls score equally |
| $< 0$ | positive control performs *worse* than the uninformative baseline |

`--calibrator drf` reports the mean/median of $\operatorname{DRF}(a)$ across perturbations.
Introduced by {cite}`Miller_2025`.

## Bound Discrimination Score (BDS)

BDS asks a simpler, binary question: **for what fraction of perturbations does the protocol
get the ordering right?**

$$
\operatorname{BDS}
= \frac{1}{|\mathcal{P}|}
  \sum_{a \in \mathcal{P}}
  \mathbf{1}\!\left[s_{\text{pos}}^{(a)} < s_{\text{neg}}^{(a)}\right]
$$

It records whether the positive control beats the negative, but not by how much.
A protocol with low BDS cannot distinguish a technical replicate from a random reference;
its scores should not be trusted regardless of their magnitude.

`--calibrator bds` reports this fraction. Introduced by {cite}`Vollenweider_2026`.

## DRF vs BDS

The two scores are complementary. BDS checks the **sign** — does
$s_{\text{pos}}^{(a)} < s_{\text{neg}}^{(a)}$? DRF checks the **magnitude** — how far along
the full dynamic range is that gap? A protocol can have high BDS (ordering consistently
correct) yet low DRF (margin negligible relative to what is achievable). Use both together:
BDS as a pass/fail gate on directionality, DRF as a quantitative measure of signal recovery.

## In practice

```bash
scperteval calibrate data/wessels23.h5ad -p pearson_ctrl,unbiased_mmd_median_pca_k=20,de_overlap_k=10 --de-method t-test
```

Run on {cite}`Wessels_2023` (157 perturbations, default `--subsample 8192`, `--seed 42`), that
gives:

| protocol | DRF (mean) | DRF (median) | BDS |
|---|---|---|---|
| `pearson_ctrl` | 0.389 | 0.414 | 0.930 |
| `unbiased_mmd_median_pca_k=20` | 0.942 | 1.000 | 0.994 |
| `de_overlap_k=10` | 0.077 | 0.000 | 0.382 |

Each row is a different regime. `unbiased_mmd_median_pca_k=20` is strong on both counts: it
almost always orders the controls correctly (BDS 0.994) *and* recovers most of the available
range (DRF 0.942). `pearson_ctrl` is directionally reliable (BDS 0.930) but converts that into
only ~39% of the dynamic range — correct, yet a blunt instrument on this dataset.
`de_overlap_k=10` fails the gate outright: at BDS 0.382 the positive control loses to the
negative more often than it wins.

A protocol with BDS < 0.5 cannot reliably order its controls — its scores should not be trusted
regardless of magnitude. A protocol with high BDS but low DRF is directionally correct but
recovers little of the available signal range.

→ See [Usage](usage.md) for the full CLI reference, all options, and `--help` output.
