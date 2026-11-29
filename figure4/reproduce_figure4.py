"""Reproduce Figure 4 (A and B) of Lundberg & Lee (2017), NeurIPS 30.

Figure 4 compares feature attributions from SHAP, LIME and (for panel B)
the original DeepLIFT with the most common human explanation of two toy
models:

  A  sickness score  f(fever, cough, congestion) = 2 if fever and cough,
     5 if exactly one of them, 0 otherwise (congestion is ignored);
     explained for a patient with all three symptoms (f = 2).
  B  max game        f = max(score_1, score_2, score_3), scores (5, 4, 0);
     the profit of $5 is shared among the three men.

The human bars cannot be re-collected here (the paper used 30 and 52
Mechanical Turk workers). They are copied from the paper and labelled as
such in every output. Everything else is computed by this script.

Run `python reproduce_figure4.py --help` for options.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

# --------------------------------------------------------------------------
# The two toy models
# --------------------------------------------------------------------------

SICK_FEATURES = ["Fever", "Cough", "Congestion"]
MAX_FEATURES = ["Man 1", "Man 2", "Man 3"]
MAX_SCORES = np.array([5.0, 4.0, 0.0])

# Values read from the paper's Figure 4 (bar heights, approximate to ~0.05).
# Human bars are the modal answer of 30 (A) and 52 (B) participants.
PAPER = {
    "A": {
        "Human": [1.0, 1.0, 0.0],
        "SHAP": [1.0, 1.0, 0.0],
        "LIME": [-1.17, -1.17, -0.07],
    },
    "B": {
        "Human": [3.0, 2.0, 0.0],
        "SHAP": [3.0, 2.0, 0.0],
        "LIME": [1.93, 0.95, -0.03],
        "Orig. DeepLIFT": [5.0, 0.0, 0.0],
    },
}


def sickness_score(x: np.ndarray) -> np.ndarray:
    """Model of Figure 4A on rows of (fever, cough, congestion) in {0, 1}."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n_present = x[:, 0] + x[:, 1]
    return np.where(n_present == 2, 2.0, np.where(n_present == 1, 5.0, 0.0))


def max_profit(x: np.ndarray) -> np.ndarray:
    """Model of Figure 4B: profit equals the best score in the team."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    return x.max(axis=1)


@dataclass(frozen=True)
class Game:
    """A model, the explained input and the reference ("missing") input."""

    name: str
    features: list[str]
    model: Callable[[np.ndarray], np.ndarray]
    x: np.ndarray
    reference: np.ndarray

    @property
    def m(self) -> int:
        return len(self.features)

    def coalition_value(self, z: np.ndarray) -> np.ndarray:
        """f(h_x(z')) for binary masks z': present -> x_i, missing -> r_i."""
        z = np.atleast_2d(z).astype(float)
        return self.model(z * self.x + (1.0 - z) * self.reference)


def sickness_game() -> Game:
    return Game("A", SICK_FEATURES, sickness_score, np.ones(3), np.zeros(3))


def max_game(scores: np.ndarray = MAX_SCORES) -> Game:
    scores = np.asarray(scores, dtype=float)
    return Game("B", [f"Man {i + 1}" for i in range(len(scores))], max_profit,
                scores, np.zeros(len(scores)))


# --------------------------------------------------------------------------
# Attribution methods
# --------------------------------------------------------------------------

def exact_shapley(game: Game) -> np.ndarray:
    """Equation 8 of the paper by full enumeration (O(M 2^M))."""
    m = game.m
    phi = np.zeros(m)
    for i in range(m):
        others = [j for j in range(m) if j != i]
        for size in range(m):
            weight = math.factorial(size) * math.factorial(m - size - 1) / math.factorial(m)
            for subset in itertools.combinations(others, size):
                z = np.zeros(m)
                z[list(subset)] = 1
                without = game.coalition_value(z)[0]
                z[i] = 1
                phi[i] += weight * (game.coalition_value(z)[0] - without)
    return phi


def banzhaf(game: Game) -> np.ndarray:
    """Banzhaf value: uniform average of marginal contributions.

    This is what an unweighted least-squares fit over all coalitions returns,
    i.e. the limit of LIME when its kernel width goes to infinity.
    """
    m = game.m
    phi = np.zeros(m)
    for i in range(m):
        others = [j for j in range(m) if j != i]
        for size in range(m):
            for subset in itertools.combinations(others, size):
                z = np.zeros(m)
                z[list(subset)] = 1
                without = game.coalition_value(z)[0]
                z[i] = 1
                phi[i] += game.coalition_value(z)[0] - without
    return phi / 2 ** (m - 1)


def max_shap(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Shapley values of g(S) = max_j (x_j if j in S else r_j) in O(M^2).

    Our own derivation (the paper's supplementary algorithm is not used).
    Write max(z) = t0 + integral over t of 1[max(z) > t].  For a fixed
    threshold t the indicator game only depends on four player types:
      a: x_j > t >= r_j  (switching j on can push the max above t)
      b: r_j > t >= x_j  (switching j on removes a value above t)
      c: both above t    (the game is constant 1, every value is 0)
      d: neither         (null player)
    For c empty, 1 - indicator is "all of b present and none of a present",
    whose Shapley values have a closed form with C = |a|! |b|! / (|a|+|b|)!:
      players in a get +C/|a|, players in b get -C/|b|.
    The indicator only changes at the sorted values of x and r, so the
    integral is a sum over at most 2M intervals, each costing O(M).
    """
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    cuts = np.unique(np.concatenate([x, r]))
    phi = np.zeros(len(x))
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        t = 0.5 * (lo + hi)  # any t inside the interval gives the same types
        x_above, r_above = x > t, r > t
        if np.any(x_above & r_above):
            continue
        a, b = x_above & ~r_above, r_above & ~x_above
        na, nb = int(a.sum()), int(b.sum())
        if na + nb == 0:
            continue
        c = math.factorial(na) * math.factorial(nb) / math.factorial(na + nb)
        if na:
            phi[a] += (hi - lo) * c / na
        if nb:
            phi[b] -= (hi - lo) * c / nb
    return phi


def original_deeplift_max(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Original DeepLIFT treatment of a max unit (gradient routing).

    Shrikumar et al. (2016/2017) pass the whole difference-from-reference of a
    max operation to the input that attains the maximum, as the gradient does.
    With summation-to-delta, that input receives max(x) - max(r).
    """
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    phi = np.zeros(len(x))
    phi[int(np.argmax(x))] = x.max() - r.max()
    return phi


def lime_kernel(distances: np.ndarray, width: float) -> np.ndarray:
    """LIME's default kernel, sqrt(exp(-d^2 / width^2))."""
    return np.sqrt(np.exp(-(distances ** 2) / width ** 2))


def cosine_distance_to_all_present(z: np.ndarray) -> np.ndarray:
    """Cosine distance of each mask to the all-ones mask (LIME image default).

    sklearn defines the cosine distance of an all-zero row as 1; we do the same.
    """
    z = np.atleast_2d(z).astype(float)
    norms = np.linalg.norm(z, axis=1)
    d = np.ones(len(z))
    ok = norms > 0
    d[ok] = 1.0 - z[ok].sum(axis=1) / (norms[ok] * math.sqrt(z.shape[1]))
    return d


def euclidean_distance_to_all_present(z: np.ndarray) -> np.ndarray:
    z = np.atleast_2d(z).astype(float)
    return np.linalg.norm(z - 1.0, axis=1)


DISTANCES = {"cosine": cosine_distance_to_all_present,
             "euclidean": euclidean_distance_to_all_present}


def lime_population(game: Game, width: float, distance: str = "cosine") -> tuple[np.ndarray, float]:
    """LIME in the infinite-sample limit.

    LIME draws Bernoulli(0.5) masks, i.e. every coalition with probability
    2^-M, so with many samples its weighted least-squares fit converges to the
    weighted fit over all 2^M coalitions computed here (Ridge alpha = 1 is
    negligible against thousands of samples).  Returns (coefficients, intercept).
    """
    z = np.array(list(itertools.product([0, 1], repeat=game.m)), dtype=float)
    y = game.coalition_value(z)
    w = lime_kernel(DISTANCES[distance](z), width)
    design = np.column_stack([np.ones(len(z)), z])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
    return beta[1:], float(beta[0])


def lime_official(game: Game, n_samples: int, seed: int, width: float = 0.25,
                  distance: str = "cosine") -> tuple[np.ndarray, float, float]:
    """One run of the official `lime.lime_base.LimeBase` on binary masks.

    Mirrors lime_image: the first row is the unperturbed instance, the rest
    are Bernoulli(0.5) masks; Ridge(alpha=1); no feature selection.
    Returns (coefficients, intercept, weighted R^2).
    """
    from lime.lime_base import LimeBase

    rng = np.random.default_rng(seed)
    z = rng.integers(0, 2, size=(n_samples, game.m)).astype(float)
    z[0] = 1.0
    y = game.coalition_value(z)
    d = DISTANCES[distance](z)
    base = LimeBase(kernel_fn=lambda dd: lime_kernel(dd, width), verbose=False,
                    random_state=seed)
    intercept, exp, score, _ = base.explain_instance_with_data(
        z, y[:, None], d, label=0, num_features=game.m, feature_selection="none")
    coef = np.zeros(game.m)
    for idx, value in exp:
        coef[idx] = value
    return coef, float(intercept), float(score)


def kernel_shap_official(game: Game) -> tuple[np.ndarray, float]:
    """The official shap.KernelExplainer with the reference as background.

    With M = 3 the explainer enumerates all coalitions, so this should match
    exact_shapley up to floating point.
    """
    import shap

    explainer = shap.KernelExplainer(lambda data: game.model(data),
                                     game.reference[None, :], link="identity")
    values = explainer.shap_values(game.x[None, :], nsamples=2 ** game.m + 10,
                                   l1_reg=0.0, silent=True)
    return np.asarray(values).reshape(-1), float(np.ravel(explainer.expected_value)[0])


# --------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------

def agreement(phi: np.ndarray, human: list[float]) -> float:
    """L1 distance to the paper's modal human answer (0 = identical)."""
    return float(np.abs(np.asarray(phi) - np.asarray(human)).sum())


def run(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    games = {"A": sickness_game(), "B": max_game()}

    rows = []          # main attribution table
    lime_runs = []     # per-repeat official LIME estimates
    ours = {}          # panel -> method -> attribution vector
    lime_spread = {}   # panel -> (p10, p90) over repeats
    for panel, game in games.items():
        f_x = float(game.model(game.x)[0])
        f_r = float(game.model(game.reference)[0])
        methods = {"SHAP (exact, Eq. 8)": exact_shapley(game)}
        ks_phi, ks_base = kernel_shap_official(game)
        methods["Kernel SHAP (shap package)"] = ks_phi
        if panel == "B":
            methods["Max SHAP (ours, O(M^2))"] = max_shap(game.x, game.reference)
            methods["Orig. DeepLIFT (max routing)"] = original_deeplift_max(game.x, game.reference)
        pop_coef, pop_int = lime_population(game, args.lime_width, "cosine")
        methods["LIME (population limit)"] = pop_coef

        estimates, intercepts = [], []
        for rep in range(args.repeats):
            coef, intercept, score = lime_official(game, args.lime_samples,
                                                   args.seed + rep, args.lime_width)
            estimates.append(coef)
            intercepts.append(intercept)
            lime_runs.append({"panel": panel, "repeat": rep, "seed": args.seed + rep,
                              **{f"phi_{i + 1}": round(float(c), 6) for i, c in enumerate(coef)},
                              "intercept": round(intercept, 6), "weighted_r2": round(score, 6)})
        estimates = np.array(estimates)
        methods["LIME (lime package, mean)"] = estimates.mean(axis=0)
        lime_spread[panel] = (np.percentile(estimates, 10, axis=0),
                              np.percentile(estimates, 90, axis=0))
        methods["Banzhaf (LIME, infinite width)"] = banzhaf(game)

        human = PAPER[panel]["Human"]
        for name, phi in methods.items():
            if name.startswith("LIME (population"):
                implied = pop_int + phi.sum()
            elif name.startswith("LIME (lime package"):
                implied = float(np.mean(intercepts)) + phi.sum()
            elif name.startswith(("SHAP", "Kernel", "Max", "Orig")):
                implied = f_r + phi.sum()
            else:
                implied = float("nan")
            rows.append({"panel": panel, "method": name,
                         **{f"phi_{i + 1}": round(float(v), 4) for i, v in enumerate(phi)},
                         "sum_phi": round(float(phi.sum()), 4),
                         "f(x)-f(ref)": round(f_x - f_r, 4),
                         "explained_output": round(implied, 4),
                         "L1_to_paper_human": round(agreement(phi, human), 4)})
        ours[panel] = {
            "SHAP": methods["SHAP (exact, Eq. 8)"],
            "LIME": methods["LIME (lime package, mean)"],
            **({"Orig. DeepLIFT": methods["Orig. DeepLIFT (max routing)"]} if panel == "B" else {}),
        }
        print(f"Panel {panel}: f(x)={f_x}, f(reference)={f_r}")
        for name, phi in methods.items():
            print(f"  {name:32s} {np.round(phi, 3)}")

    write_csv(out / "figure4_attributions.csv", rows)
    write_csv(out / "lime_repeats.csv", lime_runs)

    sweep = kernel_sweep(games)
    write_csv(out / "lime_kernel_sweep.csv", sweep)
    checks = check_max_shap(args.seed, args.check_trials)
    write_csv(out / "max_shap_check.csv", checks)

    plot_figure4(games, ours, lime_spread, out / "figure4_reproduction.png")
    plot_sweep(games, sweep, args.lime_width, out / "lime_kernel_sweep.png")
    write_summary(out, args, games, rows, sweep, checks, time.time() - started)
    print(f"Wrote results to {out.resolve()}")


def kernel_sweep(games: dict[str, Game]) -> list[dict]:
    """Population LIME coefficients as the kernel width changes."""
    widths = np.geomspace(0.1, 50, 121)  # below ~0.1 the euclidean weights underflow
    rows = []
    for panel, game in games.items():
        f_x = float(game.model(game.x)[0])
        for distance in DISTANCES:
            for w in widths:
                coef, intercept = lime_population(game, float(w), distance)
                rows.append({"panel": panel, "distance": distance, "width": round(float(w), 6),
                             **{f"phi_{i + 1}": round(float(c), 6) for i, c in enumerate(coef)},
                             "intercept": round(intercept, 6),
                             "local_accuracy_gap": round(intercept + coef.sum() - f_x, 6)})
    return rows


def check_max_shap(seed: int, trials: int) -> list[dict]:
    """Max SHAP against brute force on random games, with timings."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in (3, 5, 8, 10, 12):
        worst, t_fast, t_slow = 0.0, 0.0, 0.0
        for _ in range(trials):
            x = rng.integers(0, 10, size=m).astype(float)
            r = rng.integers(0, 10, size=m).astype(float)
            game = Game("rand", [str(i) for i in range(m)], max_profit, x, r)
            t0 = time.perf_counter(); fast = max_shap(x, r); t1 = time.perf_counter()
            slow = exact_shapley(game); t2 = time.perf_counter()
            worst = max(worst, float(np.abs(fast - slow).max()))
            t_fast += t1 - t0; t_slow += t2 - t1
        rows.append({"M": m, "trials": trials, "max_abs_error": f"{worst:.2e}",
                     "max_shap_ms": round(1e3 * t_fast / trials, 4),
                     "enumeration_ms": round(1e3 * t_slow / trials, 4)})
    return rows


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------

COLORS = {"Human": "#b8b8b8", "SHAP": "#1f84e0", "LIME": "#1cbf5b",
          "Orig. DeepLIFT": "#f0284e"}


def plot_figure4(games, ours, lime_spread, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, panel in zip(axes, ["A", "B"]):
        game = games[panel]
        methods = ["Human"] + list(ours[panel])
        width = 0.8 / len(methods)
        pos = np.arange(game.m)
        for k, method in enumerate(methods):
            offset = (k - (len(methods) - 1) / 2) * width
            if method == "Human":
                vals = np.array(PAPER[panel]["Human"])
                ax.bar(pos + offset, vals, width * 0.92, color=COLORS[method],
                       hatch="//", edgecolor="white", linewidth=0)
            else:
                vals = ours[panel][method]
                ax.bar(pos + offset, vals, width * 0.92, color=COLORS[method])
            if method == "LIME":
                lo, hi = lime_spread[panel]
                ax.vlines(pos + offset, lo, hi, color="#333333", linewidth=1.2)
            # paper's bar height as a short black tick for direct comparison
            ax.hlines(PAPER[panel][method], pos + offset - width * 0.46,
                      pos + offset + width * 0.46, color="black", linewidth=1.4)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set_xticks(pos, game.features)
        ax.set_ylabel("feature attribution value")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        title = ("(A) Sickness score, f(x) = 2" if panel == "A"
                 else "(B) Max game, profit = $5")
        ax.set_title(title, loc="left", fontsize=11)
        handles = [Patch(facecolor=COLORS["Human"], hatch="//", edgecolor="white",
                         label="Human (from paper)")]
        handles += [Patch(facecolor=COLORS[m], label=f"{m} (ours)") for m in ours[panel]]
        handles.append(plt.Line2D([], [], color="black", linewidth=1.4, label="paper's bar height"))
        ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper right")
    axes[0].set_ylim(-1.6, 1.6)
    axes[1].set_ylim(-0.5, 5.8)
    fig.text(0.01, 0.01, "Our reproduction. Human bars and black ticks are read from "
             "Lundberg & Lee (2017), Fig. 4. LIME whiskers: 10th-90th percentile over repeats.",
             fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_sweep(games, sweep, chosen_width, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, panel in zip(axes, ["A", "B"]):
        game = games[panel]
        shap_vals = exact_shapley(game)
        shades = ["#1cbf5b", "#0d7a36"] if panel == "A" else ["#1cbf5b", "#0d7a36", "#7fd9a1"]
        feats = [0] if panel == "A" else [0, 1]
        for j, i in enumerate(feats):
            for distance, style in (("cosine", "-"), ("euclidean", ":")):
                pts = [(r["width"], r[f"phi_{i + 1}"]) for r in sweep
                       if r["panel"] == panel and r["distance"] == distance]
                w, v = zip(*pts)
                ax.plot(w, v, style, color=shades[j], linewidth=2,
                        label=f"LIME {game.features[i]}, {distance} distance")
            ax.axhline(shap_vals[i], color="#1f84e0", linewidth=1.2, linestyle="--")
            ax.text(48, shap_vals[i] + 0.08, f"SHAP {game.features[i]} = {shap_vals[i]:g}",
                    ha="right", fontsize=8, color="#1f84e0")
        ax.axvline(chosen_width, color="#777777", linewidth=0.8)
        ax.text(chosen_width / 1.08, 0.85, f"width {chosen_width:g}\n(lime_image\ndefault)",
                fontsize=8, color="#555555", va="top", ha="right",
                transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xlabel("LIME kernel width")
        ax.set_ylabel("LIME coefficient")
        ax.set_title(f"({panel}) " + ("Sickness score" if panel == "A" else "Max game"),
                     loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#eeeeee", linewidth=0.6)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(out, args, games, rows, sweep, checks, seconds) -> None:
    import lime
    import shap
    import sklearn

    lines = ["Figure 4 reproduction: Lundberg & Lee (2017)",
             f"Command settings: {json.dumps(vars(args))}",
             f"Python {platform.python_version()}, numpy {np.__version__}, shap {shap.__version__}, "
             f"lime {getattr(lime, '__version__', '0.2.0.1')}, scikit-learn {sklearn.__version__}",
             f"Runtime: {seconds:.1f} s", ""]
    for panel, game in games.items():
        lines.append(f"Panel {panel}: x = {game.x.tolist()}, reference = {game.reference.tolist()}, "
                     f"f(x) = {game.model(game.x)[0]:g}, f(reference) = {game.model(game.reference)[0]:g}")
        lines.append(f"  Paper (read from figure): {PAPER[panel]}")
        for r in rows:
            if r["panel"] == panel:
                vals = [r[f"phi_{i + 1}"] for i in range(game.m)]
                lines.append(f"  {r['method']:32s} {vals}  sum={r['sum_phi']}  "
                             f"explained output={r['explained_output']}  L1 to human={r['L1_to_paper_human']}")
        lines.append("")
    lines.append("LIME local-accuracy gap at the chosen width (intercept + sum(coef) - f(x)):")
    for panel, game in games.items():
        coef, intercept = lime_population(game, args.lime_width, "cosine")
        gap = intercept + coef.sum() - game.model(game.x)[0]
        lines.append(f"  Panel {panel}, width {args.lime_width:g}: {gap:.4f}")
    lines.append("")
    lines.append("Max SHAP vs brute-force enumeration:")
    for c in checks:
        lines.append(f"  M={c['M']:>2}: max |error| {c['max_abs_error']}, "
                     f"{c['max_shap_ms']} ms vs {c['enumeration_ms']} ms per game")
    lines.append("")
    three = max_game(np.array([5.0, 4.0, 3.0]))
    lines.append("Extra case, max game with scores (5, 4, 3): Shapley "
                 f"{np.round(exact_shapley(three), 4).tolist()}, Banzhaf "
                 f"{np.round(banzhaf(three), 4).tolist()} (they differ once three players matter).")
    (out / "run_summary.txt").write_text("\n".join(lines) + "\n")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output-dir", default="results")
    p.add_argument("--lime-samples", type=int, default=5000,
                   help="perturbation samples per LIME run (lime_image default is 1000)")
    p.add_argument("--lime-width", type=float, default=0.25,
                   help="LIME kernel width; 0.25 is the lime_image default")
    p.add_argument("--repeats", type=int, default=200, help="independent LIME runs")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--check-trials", type=int, default=50,
                   help="random games per size in the Max SHAP check")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
