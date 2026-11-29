# Reproducing SHAP: COMP3314 Group 19

Code for the reproduction part of our COMP3314 (The University of Hong Kong) group
project on:

> Scott M. Lundberg and Su-In Lee. **A Unified Approach to Interpreting Model
> Predictions.** *Advances in Neural Information Processing Systems 30* (NIPS 2017),
> pp. 4765–4774. [Paper](https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf) ·
> [arXiv:1705.07874](https://arxiv.org/abs/1705.07874) · [Official SHAP code](https://github.com/shap/shap)

The paper introduces SHAP values: the unique additive feature attribution that
satisfies local accuracy, missingness and consistency. It also proposes ways to
estimate them, including Kernel SHAP, Max SHAP and Deep SHAP. We reproduced its
three experimental figures.

## What is here

| Folder | Paper figure | What it reproduces | Scope |
| --- | --- | --- | --- |
| [`figure3a/`](figure3a) | Fig. 3A | Kernel SHAP vs. Shapley sampling vs. LIME on a dense 10-feature decision tree | Full design, synthetic stand-in tree |
| [`figure3b/`](figure3b) | Fig. 3B | The same comparison on a sparse tree (3 of 100 features used) | Full design, synthetic stand-in tree |
| [`figure4/`](figure4) | Fig. 4A, 4B | SHAP, LIME and original DeepLIFT on the sickness-score and max-profit games | All method bars; human bars copied from the paper |
| [`MNIST/`](MNIST) | Fig. 5A, 5B | Attribution-guided pixel masking (8 → 3) on an MNIST CNN | Partial: new CNN, Kernel SHAP and LIME only |

Each folder has its own README with full setup details, design choices, outputs and
sources. The paper does not release its models, data or exact settings. Our numbers
are from our own stand-ins and should be compared with the paper's figures in shape
and ranking, not in exact value.

## Quick start

Python 3.11–3.13 is recommended. Each folder is self-contained and has its own
`requirements.txt`. Run the commands from inside the folder.

```bash
# Figure 3A (shap, lime, scikit-learn)
cd figure3a
python -m pip install -r requirements.txt
python replicate_figure3a.py --output-dir rerun

# Figure 3B (NumPy only)
cd figure3b
python -m pip install -r requirements.txt
python reproduce_fig3b.py

# Figure 4 (about 25 s on a laptop CPU)
cd figure4
python -m pip install -r requirements.txt
python -m unittest -v
python reproduce_figure4.py

# Figure 5 / MNIST (downloads MNIST; the 50k run takes the longest)
cd MNIST
python -m pip install -r requirements.txt
python -m unittest -v
python mnist_experiment.py train --epochs 3 --checkpoint checkpoints/cnn.pt
python mnist_experiment.py run --profile paper-budget --output results/50k-rerun
```

The committed `results/` folders contain the runs described in our report.

## Main results

| Figure | Our result | Paper | Agreement |
| --- | --- | --- | --- |
| 3A | Both Shapley estimators centre on the exact value 3.625. Kernel SHAP's RMSE falls from 2.61 to 0.023 as the budget grows (sampling: 0.29 to 0.072). LIME settles near 6.15. | Kernel SHAP converges fastest; LIME differs | Yes, at overlapping budgets |
| 3B | All methods centre on the exact value 0.396. At 1,000 queries the RMSE is 0.0072 for our Kernel SHAP, 0.0037 for sampling and 0.0033 for the LIME-style surrogate. | Kernel SHAP best; LIME biased | No. Our own Kernel SHAP lacks the `shap` library's sampling refinements |
| 4A | SHAP (1, 1, 0); LIME (−1.14, −1.15, −0.07) | SHAP (1, 1, 0); LIME ≈ (−1.17, −1.17, −0.07) | Yes, within 0.03 |
| 4B | SHAP (3, 2, 0); LIME (1.92, 0.92, −0.03); original DeepLIFT (5, 0, 0) | Same values, LIME ≈ (1.93, 0.95, −0.03) | Yes, within 0.03 |
| 5B | Median Δ log-odds 15.7 (Kernel SHAP) and 14.9 (LIME), against about 6.4 for size-matched random masks. SHAP flips 14/20 images to a 3, LIME 7/20. | Medians roughly 47 (SHAP), 41 (LIME) | Ranking yes, magnitude no (different CNN) |

Our report discusses the discrepancies: Figure 3B's ranking, the Figure 5
magnitudes, and why LIME disagrees in Figure 4.

## Our code and reused code

| Folder | Written by us | Reused via library calls |
| --- | --- | --- |
| `figure3a/` | Synthetic data and tree, exact Shapley enumeration, permutation Shapley sampling, experiment loop and plot | `shap.KernelExplainer`, `lime.lime_tabular.LimeTabularExplainer`, scikit-learn decision tree |
| `figure3b/` | Everything: the tree, exact reference, Kernel SHAP-style weighted regression, Shapley sampling, LIME-style surrogate, plot | NumPy only |
| `figure4/` | Toy models, exact Shapley and Banzhaf enumeration, an O(M²) Max SHAP algorithm, the original DeepLIFT max rule, infinite-sample LIME, kernel-width study, tests | `shap.KernelExplainer` (cross-check), `lime.lime_base.LimeBase` |
| `MNIST/` | CNN and training, binary-pixel LIME adapter, sample selection, masking rule, log-odds metric, matched random controls, diagnostics, tests | `shap.KernelExplainer`, `lime.lime_base.LimeBase`, PyTorch, torchvision MNIST |

We did not copy code from the paper's authors. Where we followed their protocol,
for example the MNIST masking rule from the DeepLIFT notebook, the folder README
says so and cites the source.

## Team

| Member | Contribution |
| --- | --- |
| Meng Yuxuan (3036720577) | _TODO_ |
| Myat Su Mon (3036445878) | _TODO_ |
| Aidana Medetova (3036191556) | _TODO_ |
| Shreyansh Mishra (3036241193) | Report Section 2 (methods, Kernel SHAP pseudocode, course-topic table); Figure 4A/4B reproduction (`figure4/`): toy models, exact Shapley enumeration, O(M²) Max SHAP algorithm, LIME and DeepLIFT baselines, LIME kernel-width study, tests |

## References

- Lundberg & Lee (2017), the paper above.
- Ribeiro, Singh & Guestrin (2016), "Why Should I Trust You?": LIME. [Code](https://github.com/marcotcr/lime)
- Shrikumar, Greenside & Kundaje (2017), Learning Important Features Through Propagating Activation Differences: DeepLIFT. [arXiv:1704.02685](https://arxiv.org/abs/1704.02685)
- Štrumbelj & Kononenko (2014), Explaining prediction models and individual predictions with feature contributions: Shapley sampling.
