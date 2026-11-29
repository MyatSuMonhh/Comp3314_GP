# Figure 3A replication on synthetic data

Lundberg and Lee (2017), *A Unified Approach to Interpreting Model Predictions*, Figure 3A and Section 5.1. https://arxiv.org/abs/1705.07874

## Run

In a terminal, unzip the folder and run these commands from inside it. Python 3.12 was used to verify the experiment.

```bash
python -m pip install -r requirements.txt
python replicate_figure3a.py --repeats 10 --output-dir preview
python replicate_figure3a.py --output-dir rerun
```

In Google Colab, upload `replicate_figure3a.py` and `requirements.txt` to the Files pane, then run:

```python
%pip install -r requirements.txt
!python replicate_figure3a.py --output-dir rerun
```

## Data and reference

- `sample_data.csv` contains all 1,024 combinations of ten binary features, `x0` through `x9`, plus the regression target. The target is the sum of each feature multiplied by its one-based index, plus `8*x0*x1`. The interaction makes the contribution of `x0` depend on `x1`.
- `background.csv` contains 32 seeded binary rows. To score a subset, keep the input's values for the features in that subset, take the other values from each background row, then average the tree's 32 predictions.
- The script regenerates both CSVs deterministically. It trains one regression tree, checks that all ten features are used in splits, and explains the all-ones input. The tree predicts 63, the background average is 31.6875, and enumerating all 1,024 subsets gives an exact Shapley attribution of 3.625 for `x0` under this background definition.

## Reading the plot

- The x-axis counts input rows sent to the prediction function, including any baseline and input rows that the explainer evaluates. The trial budget is a cap. Shapley sampling consumes two rows per draw and can leave one unused. The CSV records the cap and actual count.
- The y-axis is the signed attribution for `x0`. The dashed line is the exact reference. The curves show medians and shading covers the 10th to 90th percentiles across 200 trials per method and budget.
- Kernel SHAP uses the pinned package with AIC-based feature selection and an unpenalized refit. At low budgets the feature-selection solver can warn about redundant regressors. Shapley sampling uses one random order and one background row per draw. LIME uses categorical perturbations with frequencies estimated from the same background, and its own local weighting and regression. Its coefficient and the Shapley value represent different attribution rules.
- `attribution_estimates.csv` contains the 4,200 individual estimates. `figure3a_replication.png` plots those estimates.

Figure 3A motivates the comparison design. The data, tree, background, input, settings, and budgets here are specified for this synthetic replication, so curve heights and relative performance can differ from the published figure.
