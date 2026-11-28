"""Consistent high-resolution figures for the three experiments."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import gaussian_filter1d

from algorithms import ALGORITHMS, Run
from functions import BENCHMARKS, HIMMELBLAU
from experiments import SENSITIVITY_STARTS


COLORS = {"GD": "#1b5e9e", "Adam": "#c04a52", "CG": "#db7130",
          "BFGS": "#228866", "Nelder-Mead": "#884a9f"}
MARKERS = {"GD": "o", "Adam": "P", "CG": "s", "BFGS": "D",
           "Nelder-Mead": "^"}


def setup_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 13, "axes.labelsize": 11,
                         "legend.fontsize": 9, "figure.dpi": 120,
                         "savefig.dpi": 240, "axes.spines.top": False,
                         "axes.spines.right": False})


def save(fig, path: Path):
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def convergence_figures(main_runs: dict, output_dir: Path):
    for benchmark in BENCHMARKS:
        fig, ax = plt.subplots(figsize=(8.2, 5.2), layout="constrained")
        ax.set_xscale("symlog", linthresh=1)
        for algorithm in ALGORITHMS:
            run: Run = main_runs[(benchmark.name, algorithm)]
            iterations = np.arange(len(run.objective_history))
            values = np.maximum(run.objective_history, 1e-16)
            label = algorithm if run.solver_success else f"{algorithm} (solver failed)"
            if len(iterations) <= 200:
                # Smooth only the displayed line in axis coordinates; markers
                # and all exported objective histories remain raw solver values.
                x_transform = ax.xaxis.get_transform()
                axis_iterations = x_transform.transform(iterations)
                dense_axis_iterations = np.linspace(
                    axis_iterations[0], axis_iterations[-1], 1600)
                dense_log_values = np.interp(
                    dense_axis_iterations, axis_iterations, np.log10(values))
                smooth_log_values = gaussian_filter1d(
                    dense_log_values, sigma=18, mode="nearest")
                smooth_log_values[0] = np.log10(values[0])
                smooth_log_values[-1] = np.log10(values[-1])
                smooth_iterations = x_transform.inverted().transform(
                    dense_axis_iterations)
                smooth_values = 10 ** smooth_log_values
            else:
                smooth_iterations, smooth_values = iterations, values
            ax.plot(smooth_iterations, smooth_values, label=label,
                    color=COLORS[algorithm], linewidth=1.8, antialiased=True,
                    solid_capstyle="round", solid_joinstyle="round")
            ax.plot(iterations, values, linestyle="none", color=COLORS[algorithm],
                    marker=MARKERS[algorithm], markersize=4,
                    markevery=max(1, len(iterations) // 12))
            if not run.solver_success:
                ax.scatter([iterations[-1]], [values[-1]], marker="x", s=80,
                           color=COLORS[algorithm], zorder=5)
        ax.set(xlabel="Iteration", ylabel="Objective value (log scale)",
               title=f"{benchmark.name}: convergence from {benchmark.main_start}")
        ax.set_yscale("log")
        ax.set_xlim(left=0)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="best", frameon=True)
        ax.text(0.99, 0.01, "Values below 1e-16 displayed at 1e-16",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                color="#555555")
        save(fig, output_dir / f"{benchmark.name.lower()}_convergence_v3.png")


def sensitivity_figure(sensitivity_runs: dict, output_dir: Path):
    x = np.linspace(-5.3, 5.3, 360)
    y = np.linspace(-5.1, 5.1, 360)
    xx, yy = np.meshgrid(x, y)
    a = xx**2 + yy - 11
    b = xx + yy**2 - 7
    zz = a**2 + b**2
    fig, ax = plt.subplots(figsize=(8.4, 7.0), layout="constrained")
    levels = [0.1, 1, 3, 10, 25, 50, 100, 200, 400, 800]
    contours = ax.contour(xx, yy, zz, levels=levels, colors="#8f98a1",
                          linewidths=0.75, alpha=0.7)
    ax.clabel(contours, levels=[1, 10, 50, 200, 800], inline=True, fontsize=7)

    minima = np.asarray(HIMMELBLAU.minima)
    ax.scatter(minima[:, 0], minima[:, 1], marker="*", s=220,
               facecolor="#f6c445", edgecolor="black", linewidth=0.8,
               zorder=6, label="Known global minima")
    for point_name, start in SENSITIVITY_STARTS.items():
        ax.scatter(*start, marker="X", s=90, facecolor="white",
                   edgecolor="black", linewidth=1.3, zorder=7)
        ax.annotate(point_name, start, xytext=(5, 6), textcoords="offset points",
                    fontsize=9, weight="bold")

    # Light trajectories help connect starts to destinations. Final markers
    # remain visible even where several algorithms share one minimum.
    for (point_name, algorithm), run in sensitivity_runs.items():
        path = np.asarray(run.trajectory)
        ax.plot(path[:, 0], path[:, 1], color=COLORS[algorithm],
                linewidth=0.9, alpha=0.37, zorder=2)
        ax.scatter(run.solution[0], run.solution[1], marker=MARKERS[algorithm],
                   s=48, facecolor=COLORS[algorithm], edgecolor="white",
                   linewidth=0.5, alpha=0.85, zorder=8)
    handles = [Line2D([0], [0], marker="*", linestyle="none", color="black",
                      markerfacecolor="#f6c445", markersize=13,
                      label="Known minima"),
               Line2D([0], [0], marker="X", linestyle="none", color="black",
                      markerfacecolor="white", markersize=9,
                      label="Initial points")]
    handles += [Line2D([0], [0], color=COLORS[a], marker=MARKERS[a],
                       markersize=6, label=a) for a in ALGORITHMS]
    ax.legend(handles=handles, loc="upper center", ncol=4, frameon=True)
    ax.set(xlabel="x", ylabel="y", title="Himmelblau: sensitivity to initial points",
           xlim=(-5.3, 5.3), ylim=(-5.1, 5.1))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.15)
    save(fig, output_dir / "himmelblau_contour_sensitivity_p4_-3_-1.png")


def comparison_figures(runtime_rows: list[dict], output_dir: Path):
    datasets = [
        ("median_runtime_seconds", "Median runtime (milliseconds)",
         "runtime_comparison.png", 1000.0),
        ("iterations", "Iterations", "iteration_comparison.png", 1.0),
        ("function_evaluations", "Function evaluations",
         "function_evaluation_comparison.png", 1.0),
    ]
    for key, ylabel, filename, scale in datasets:
        fig, ax = plt.subplots(figsize=(8.0, 5.2), layout="constrained")
        centers = np.arange(len(BENCHMARKS))
        width = 0.16
        baseline = 0.1 if scale != 1 else 1.0
        for i, algorithm in enumerate(ALGORITHMS):
            rows = [next(row for row in runtime_rows
                         if row["function"] == b.name and row["algorithm"] == algorithm)
                    for b in BENCHMARKS]
            heights = [float(row[key]) * scale for row in rows]
            bars = ax.bar(centers + (i - (len(ALGORITHMS) - 1) / 2) * width,
                          [h - baseline for h in heights], bottom=baseline,
                          width=width,
                          color=COLORS[algorithm], label=algorithm)
            labels = [f"{h:.1f}" if scale != 1 and h < 100 else f"{h:.0f}"
                      for h in heights]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
        ax.set_xticks(centers, [b.name for b in BENCHMARKS])
        ax.set(ylabel=ylabel + " (log scale)",
               title=ylabel + " by algorithm and function")
        ax.set_yscale("log")
        ax.set_ylim(bottom=baseline)
        ax.grid(axis="y", which="major", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(ncol=3, loc="upper center")
        ax.margins(y=0.2)
        save(fig, output_dir / filename)


def create_figures(main_runs: dict, sensitivity_runs: dict,
                   runtime_rows: list[dict], output_dir: Path):
    setup_style()
    convergence_figures(main_runs, output_dir)
    sensitivity_figure(sensitivity_runs, output_dir)
    comparison_figures(runtime_rows, output_dir)
