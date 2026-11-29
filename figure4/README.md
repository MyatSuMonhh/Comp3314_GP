# Figure 4A and 4B: agreement with human explanations

COMP3314 group project. This folder reproduces the attribution bars of Figure 4 in
**Lundberg & Lee (2017), A Unified Approach to Interpreting Model Predictions**,
NIPS 30, pp. 4765–4774 (arXiv:1705.07874v2), Section 5.2.

**Scope:** every non-human bar of Figure 4 (SHAP and LIME in panel A; SHAP, LIME and
original DeepLIFT in panel B) is recomputed from the model definitions in the
caption. The **human bars are not reproduced**: the paper used 30 and 52 Amazon
Mechanical Turk workers, and we did not run a new survey. Wherever the human
answer appears (plot, CSV, agreement metric) it is copied from the paper and
labelled as such.

## Run

Python 3.11–3.13. From this directory:

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest -v
python3 reproduce_figure4.py
```

The default run takes about 25 s on a laptop CPU. Options:

```bash
python3 reproduce_figure4.py --repeats 50 --lime-samples 1000 --output-dir results/quick
python3 reproduce_figure4.py --lime-width 1.0 --output-dir results/width1
```

`--repeats` is the number of independent LIME runs (default 200), `--lime-samples`
the perturbations per run (default 5,000), and `--lime-width` the LIME kernel width
(default 0.25, the `lime_image` default).

## The two models

| Panel | Model | Explained input | Reference ("missing") |
| --- | --- | --- | --- |
| A | sickness score: 2 if fever **and** cough, 5 if exactly one, 0 otherwise; congestion is ignored | fever = cough = congestion = 1, so f(x) = 2 | all symptoms absent, f = 0 |
| B | profit = max(score₁, score₂, score₃) | scores (5, 4, 0), so profit = $5 | all scores 0, profit = $0 |

The caption does not say whether congestion is present in panel A. We assume it is,
because the paper's LIME gives congestion a small nonzero value, which LIME cannot
produce for a feature already at its reference value.

## Methods

| Method | Implementation |
| --- | --- |
| SHAP | Equation 8 of the paper by full enumeration (ours), cross-checked with the official `shap.KernelExplainer` (`link="identity"`, `l1_reg=0`, single reference row as background). With 3 features Kernel SHAP enumerates all 8 coalitions, so it is exact. |
| Max SHAP | Our own O(M²) algorithm for the Shapley values of a max function (docstring of `max_shap`). It splits max into threshold indicators, solves each indicator game in closed form and sums over the sorted input and reference values. Written from scratch; the paper's supplementary pseudocode was not used. |
| Orig. DeepLIFT | The original DeepLIFT treatment of max units, which routes the whole difference from reference to the argmax input, as the gradient does. |
| LIME | Official `lime.lime_base.LimeBase` on binary feature masks, set up like `lime_image`: Bernoulli(0.5) masks with the first row unperturbed, cosine distance to the all-present mask, kernel `sqrt(exp(-d²/w²))` with w = 0.25, Ridge(alpha = 1), no feature selection. Also computed in the infinite-sample limit as a weighted least-squares fit over all 2^M coalitions (`lime_population`). |
| Banzhaf | Unweighted average of marginal contributions; the limit of LIME as the kernel width grows. Used in the extension below. |

## Results

From `results/run_summary.txt` (seed 2026, 200 LIME repeats × 5,000 samples).

| Panel A | Fever | Cough | Congestion |
| --- | ---: | ---: | ---: |
| Human, from paper | 1 | 1 | 0 |
| SHAP, paper | 1 | 1 | 0 |
| **SHAP, ours** (enumeration = `shap` package) | **1.000** | **1.000** | **0.000** |
| LIME, paper (read from figure) | ≈ −1.17 | ≈ −1.17 | ≈ −0.07 |
| **LIME, ours** (mean, 10th–90th pct.) | **−1.144** (−1.21, −1.08) | **−1.146** (−1.21, −1.08) | **−0.066** (−0.10, −0.03) |
| LIME, infinite-sample limit | −1.154 | −1.154 | −0.064 |

| Panel B | Man 1 | Man 2 | Man 3 |
| --- | ---: | ---: | ---: |
| Human, from paper | 3 | 2 | 0 |
| SHAP, paper | 3 | 2 | 0 |
| **SHAP, ours** (enumeration = `shap` package = our Max SHAP) | **3.000** | **2.000** | **0.000** |
| LIME, paper (read from figure) | ≈ 1.93 | ≈ 0.95 | ≈ −0.03 |
| **LIME, ours** (mean, 10th–90th pct.) | **1.922** (1.89, 1.95) | **0.923** (0.89, 0.96) | **−0.035** (−0.05, −0.02) |
| Orig. DeepLIFT, paper | 5 | 0 | 0 |
| **Orig. DeepLIFT, ours** | **5** | **0** | **0** |

All bars of Figure 4 except the human ones are reproduced. The SHAP and DeepLIFT
values match exactly because they are deterministic. Our LIME bars fall within
about 0.03 of the heights we read off the paper's figure, and the paper's values
sit inside our 10th–90th percentile range. The paper does not report LIME's
settings for this experiment. Our match suggests the authors used the same
image-style binary-mask setup as in their MNIST experiment, with the default
kernel width of 0.25.

`figure4_reproduction.png` redraws the figure. Coloured bars are ours, hatched grey
bars are the paper's human answers, and black ticks mark the paper's bar heights.

### Why LIME disagrees, and what that costs

* **Local accuracy fails.** LIME's intercept plus its coefficients does not give
  back the prediction: 2.65 instead of 2 in panel A, and 5.32 instead of 5 in panel B.
  SHAP recovers both exactly.
* **The kernel decides the answer.** `lime_kernel_sweep.png` refits LIME at kernel
  widths from 0.1 to 50. With a narrow kernel LIME reports the effect of removing
  one feature from the full input: fever moves the score from 5 to 2, so it gets −3.
  With a wide kernel the fit weights all coalitions equally and returns the
  Banzhaf value, which for these games equals SHAP. The paper's bars correspond to
  one point on this curve, and the distance metric (cosine or Euclidean) moves the
  curve substantially.
* **Wide-kernel LIME is not SHAP in general.** Banzhaf and Shapley values agree
  here only because each game has two relevant players. For a max game with
  scores (5, 4, 3), Shapley gives (2.5, 1.5, 1.0) and Banzhaf gives (2.25, 1.25, 0.75),
  which do not sum to the $5 profit. Theorem 2's kernel is what fixes this.
* **Max SHAP is exact and fast.** Our O(M²) algorithm matches brute force
  enumeration to within 6e-14 on 250 random games with M up to 12, including ties
  (`max_shap_check.csv`). At M = 12 it takes about 0.15 ms per game, against about 360 ms
  for enumeration (timings vary by machine).

### Limits of this reproduction

The human study is the actual evidence in Figure 4, and we did not reproduce it.
Our work confirms that the method bars are computed as described and explains
LIME's values, but it gives no new evidence about agreement with people. The
paper also reports only the *modal* human answer, without the distribution. Bar
heights for the paper were read from the published figure, so they are accurate
to about ±0.05.

## Outputs

| File | Meaning |
| --- | --- |
| `results/figure4_reproduction.png` | Our version of Figure 4, with the paper's values overlaid |
| `results/figure4_attributions.csv` | Every method's attributions, their sum, the output they imply, and the L1 distance to the paper's human answer |
| `results/lime_repeats.csv` | All 200 official LIME runs per panel (coefficients, intercept, weighted R²) |
| `results/lime_kernel_sweep.csv`, `.png` | LIME coefficients and local-accuracy gap versus kernel width, for cosine and Euclidean distances |
| `results/max_shap_check.csv` | Max SHAP error and timing against enumeration |
| `results/run_summary.txt` | Settings, package versions and all numbers above |

## Contributions and reused code

**Our implementation:** both toy models, exact Shapley and Banzhaf enumeration,
the O(M²) Max SHAP algorithm and its derivation, the original DeepLIFT max rule,
the infinite-sample LIME computation, the kernel-width study, plots and tests.

**Library calls:** `shap.KernelExplainer` (cross-check only), `lime.lime_base.LimeBase`,
NumPy, scikit-learn (inside LIME) and matplotlib. We did not write Kernel SHAP or
LIME from scratch.

### Sources

- Lundberg & Lee (2017), [paper](https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf), Figure 4 and Section 5.2.
- [SHAP source](https://github.com/shap/shap); [LIME source](https://github.com/marcotcr/lime) (`lime_base.py`, `lime_image.py`).
- Shrikumar, Greenside & Kundaje (2017), [DeepLIFT](https://arxiv.org/abs/1704.02685), for the max-unit rule.
- Banzhaf (1965) and Shapley (1953) for the two allocation rules.
