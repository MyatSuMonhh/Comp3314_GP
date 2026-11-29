"""Synthetic replication of Figure 3A from Lundberg and Lee (2017).

Install: python -m pip install numpy scikit-learn matplotlib shap==0.49.1 lime==0.2.0.1
Run:     python replicate_figure3a.py
Preview: python replicate_figure3a.py --repeats 10
"""
import argparse
import csv
from itertools import product
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import shap
from sklearn.tree import DecisionTreeRegressor


FEATURES = [f"x{i}" for i in range(10)]
TARGET_FEATURE = 0
# Kernel SHAP uses 32 rows per interior coalition, plus 32 baseline rows and
# one row for the input itself. Use the same budget cap for every method.
KERNEL_SAMPLES = [16, 24, 40, 64, 100, 160, 256]


class CountedPrediction:
    """Count rows even when the explainer evaluates them in a batch."""

    def __init__(self, model):
        self.model = model
        self.rows = 0

    def __call__(self, inputs):
        self.rows += len(inputs)
        return self.model.predict(inputs)


def make_data():
    """Return all binary combinations and a response with one interaction."""
    features = np.array(list(product([0, 1], repeat=len(FEATURES))))
    response = features @ np.arange(1, len(FEATURES) + 1)
    response += 8 * features[:, 0] * features[:, 1]
    return features, response


def exact_shapley(predict, x, background):
    """Enumerate subset values, then compute their Shapley-weighted differences."""
    d = len(x)
    values = {}
    for subset in product([False, True], repeat=d):
        rows = np.where(subset, x, background)
        values[subset] = predict(rows).mean()

    credits = np.zeros(d)
    for subset, value in values.items():
        size = sum(subset)
        for feature, included in enumerate(subset):
            if not included:
                expanded = subset[:feature] + (True,) + subset[feature + 1:]
                credits[feature] += (values[expanded] - value) / (d * comb(d - 1, size))
    return values[(False,) * d], credits


def sample_shapley(predict, x, background, draws, rng):
    """Estimate x0's contribution using two model rows per random order."""
    # Independent continuous draws give every feature order equal probability.
    rank_keys = rng.random((draws, len(x)))
    precedes_x0 = rank_keys < rank_keys[:, [TARGET_FEATURE]]
    background_rows = background[rng.integers(len(background), size=draws)]
    before = np.where(precedes_x0, x, background_rows)
    after = before.copy()
    after[:, TARGET_FEATURE] = x[TARGET_FEATURE]
    return (predict(after) - predict(before)).mean()


def run_trial(method, tree, x, background, kernel_samples, budget, seed):
    predict = CountedPrediction(tree)
    if method == "Kernel SHAP":
        # The pinned version uses NumPy's legacy RNG for coalition sampling.
        np.random.seed(seed)
        explainer = shap.KernelExplainer(predict, background)
        credits = explainer.shap_values(
            x[None, :], nsamples=kernel_samples, l1_reg="aic", silent=True
        )
        estimate = credits[0, TARGET_FEATURE]
    elif method == "Shapley sampling":
        estimate = sample_shapley(
            predict, x, background, budget // 2, np.random.default_rng(seed)
        )
    else:
        explainer = LimeTabularExplainer(
            background, mode="regression", categorical_features=list(range(len(x))),
            feature_names=FEATURES, feature_selection="none", random_state=seed,
        )
        explanation = explainer.explain_instance(
            x, predict, num_features=len(x), num_samples=budget
        )
        # In LIME's regression API, as_list() returns signed coefficients.
        estimate = dict(explanation.as_list())[FEATURES[TARGET_FEATURE] + "=1"]

    assert predict.rows <= budget
    return estimate, predict.rows


def save_plot(results, reference, repeats, path):
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    colors = {"Kernel SHAP": "#0072B2", "Shapley sampling": "#009E73", "LIME": "#D55E00"}
    ax.axhline(reference, color="#263238", linestyle="--", linewidth=1.4,
               label=f"Exact Shapley value ({reference:g})")
    for method, color in colors.items():
        points = []
        for samples in KERNEL_SAMPLES:
            group = [r for r in results if r[0] == method and r[1] == samples]
            rows = np.median([r[4] for r in group])
            low, median, high = np.percentile([r[5] for r in group], [10, 50, 90])
            points.append((rows, low, median, high))
        rows, low, median, high = np.array(points).T
        ax.fill_between(rows, low, high, color=color, alpha=0.16)
        ax.plot(rows, median, color=color, marker="o", markersize=4, label=method)
    ax.set_xscale("log")
    ticks = [500, 800, 1300, 2100, 3200, 5200, 8200]
    ax.set_xticks(ticks, labels=[f"{tick:,}" for tick in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Model input rows evaluated (log scale)")
    ax.set_ylabel("Estimated attribution for x0 (score points)")
    ax.set_title("Figure 3A replication on a synthetic 10-feature tree",
                 loc="left", fontsize=14, fontweight="bold", pad=22)
    ax.text(0, 1.012, f"Median and 10th–90th percentiles across {repeats} runs per budget",
            transform=ax.transAxes, color="#48565e", fontsize=10)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    features, response = make_data()
    tree = DecisionTreeRegressor(random_state=0).fit(features, response)
    split_features = tree.tree_.feature
    assert len(set(split_features[split_features >= 0])) == len(FEATURES)
    x = np.ones(len(FEATURES), dtype=int)
    background = np.random.default_rng(0).integers(0, 2, size=(32, len(x)))
    baseline, credits = exact_shapley(tree.predict, x, background)
    prediction = tree.predict(x[None, :])[0]
    assert np.isclose(baseline + credits.sum(), prediction)
    reference = credits[TARGET_FEATURE]
    print(f"Baseline: {baseline:g}. Prediction: {prediction:g}. Exact x0: {reference:g}.",
          flush=True)

    np.savetxt(args.output_dir / "sample_data.csv", np.column_stack((features, response)),
               fmt="%d", delimiter=",", header=",".join(FEATURES + ["target"]), comments="")
    np.savetxt(args.output_dir / "background.csv", background, fmt="%d", delimiter=",",
               header=",".join(FEATURES), comments="")

    results = []
    for samples in KERNEL_SAMPLES:
        budget = len(background) * (samples + 1) + 1
        for method in ("Kernel SHAP", "Shapley sampling", "LIME"):
            for repeat in range(args.repeats):
                seed = 20_260_000 + samples * 10_000 + repeat
                estimate, rows = run_trial(
                    method, tree, x, background, samples, budget, seed
                )
                results.append((method, samples, budget, repeat, rows, estimate))
        print(f"Completed budget of {budget:,} model rows", flush=True)

    with (args.output_dir / "attribution_estimates.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["method", "kernel_samples_at_budget", "row_budget", "repeat",
                         "rows_evaluated", "estimated_x0"])
        writer.writerows(results)
    save_plot(results, reference, args.repeats, args.output_dir / "figure3a_replication.png")


if __name__ == "__main__":
    main()
