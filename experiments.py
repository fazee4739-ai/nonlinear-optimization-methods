"""Validation, experiment execution, and machine-readable results."""

import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import matplotlib

from algorithms import ALGORITHMS, Run, optimize
from functions import BENCHMARKS, HIMMELBLAU, Benchmark


SENSITIVITY_STARTS = {
    "P1": (-1.5, 1.5),
    "P2": (0.0, 0.0),
    "P3": (2.0, 2.0),
    "P4": (-3.0, -1.0),
    "P5": (0.75, -2.6),
}
REPEATS = 20


def validate_gradients() -> dict:
    """Compare analytical gradients with centered finite differences."""
    points = {
        "Rosenbrock": [(-1.2, 1.0), (1.0, 1.0), (0.5, -0.3)],
        "Himmelblau": [(0.0, 0.0), (-1.5, 1.5), (3.0, 2.0)],
    }
    report = {}
    h = 1e-6
    for benchmark in BENCHMARKS:
        errors = []
        for point in points[benchmark.name]:
            x = np.asarray(point, dtype=float)
            numerical = np.zeros(2)
            for j in range(2):
                displacement = np.zeros(2)
                displacement[j] = h
                numerical[j] = (benchmark.objective(x + displacement)
                                - benchmark.objective(x - displacement)) / (2 * h)
            errors.append(float(np.max(np.abs(benchmark.gradient(x) - numerical))))
        maximum = max(errors)
        report[benchmark.name] = {"maximum_absolute_error": maximum,
                                   "points_tested": len(errors),
                                   "finite_difference_step": h}
        if maximum > 1e-5:
            raise AssertionError(f"{benchmark.name} gradient check failed: {maximum}")
    return report


def validate_minima() -> dict:
    report = {}
    for benchmark in BENCHMARKS:
        values = [benchmark.objective(np.asarray(x)) for x in benchmark.minima]
        report[benchmark.name] = {"objective_values": values,
                                   "maximum_objective": max(values)}
        if max(values) > 1e-10:
            raise AssertionError(f"{benchmark.name} minimum check failed")
    return report


def validate_run(run: Run) -> None:
    if not (np.all(np.isfinite(run.solution)) and np.isfinite(run.objective)):
        raise AssertionError(f"Non-finite final result: {run.function}/{run.algorithm}")
    if not run.trajectory or len(run.trajectory) != len(run.objective_history):
        raise AssertionError("Incomplete convergence history")
    if len(run.trajectory) != len(run.gradient_norm_history) or len(run.trajectory) != len(run.step_sizes):
        raise AssertionError("Inconsistent history lengths")
    if not all(np.all(np.isfinite(x)) for x in run.trajectory):
        raise AssertionError("Non-finite trajectory")
    if not all(np.isfinite(v) and v >= 0 for v in run.objective_history):
        raise AssertionError("Invalid objective history")
    if not np.allclose(run.solution, run.trajectory[-1], rtol=0, atol=1e-12):
        raise AssertionError("Final solution differs from trajectory endpoint")
    if not np.isclose(run.objective, run.objective_history[-1], rtol=1e-7, atol=1e-12):
        raise AssertionError("Final objective differs from history")
    if run.target_met != (run.objective <= 1e-8):
        raise AssertionError("Incorrect target flag")
    if run.algorithm in ("GD", "Adam") and run.solver_success != (run.status == 0):
        raise AssertionError("Incorrect manual optimizer success flag")


def result_row(run: Run) -> dict:
    return {
        "function": run.function, "algorithm": run.algorithm,
        "initial_x": run.start[0], "initial_y": run.start[1],
        "final_x": run.solution[0], "final_y": run.solution[1],
        "final_objective": run.objective, "iterations": run.iterations,
        "function_evaluations": run.function_evaluations,
        "gradient_evaluations": run.gradient_evaluations if run.algorithm != "Nelder-Mead" else "",
        "solver_success": run.solver_success, "target_met_1e-8": run.target_met,
        "solver_status": run.status, "solver_message": run.message,
        "history_objective_evaluations": run.history_objective_evaluations,
        "history_gradient_evaluations": run.history_gradient_evaluations,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_environment() -> dict:
    details = {
        "python": sys.version, "platform": platform.platform(),
        "processor": platform.processor(), "machine": platform.machine(),
        "logical_cpu_count": __import__("os").cpu_count(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "runtime_clock": "time.perf_counter", "timing_repeats": REPEATS,
        "runtime_std_definition": "sample standard deviation (ddof=1)",
    }
    try:
        import psutil
        details["physical_cpu_count"] = psutil.cpu_count(logical=False)
        details["memory_total_bytes"] = psutil.virtual_memory().total
    except ImportError:
        pass
    return details


def execute(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = {"gradients": validate_gradients(), "known_minima": validate_minima()}
    (output_dir / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (output_dir / "environment.json").write_text(
        json.dumps(collect_environment(), indent=2), encoding="utf-8")

    main_runs = {}
    main_rows = []
    history_rows = []
    for benchmark in BENCHMARKS:
        for algorithm in ALGORITHMS:
            run = optimize(benchmark, algorithm, benchmark.main_start)
            validate_run(run)
            main_runs[(benchmark.name, algorithm)] = run
            main_rows.append(result_row(run))
            for iteration, (x, f, norm, alpha) in enumerate(zip(
                    run.trajectory, run.objective_history,
                    run.gradient_norm_history, run.step_sizes)):
                history_rows.append({"function": benchmark.name, "algorithm": algorithm,
                                     "iteration": iteration, "x": x[0], "y": x[1],
                                     "objective": f,
                                     "gradient_norm": norm if np.isfinite(norm) else "",
                                     "step_size": alpha if np.isfinite(alpha) else ""})
            print(f"Main {benchmark.name:11s} {algorithm:11s}: f={run.objective:.3e}, "
                  f"nit={run.iterations}, success={run.solver_success}", flush=True)
    write_csv(output_dir / "main_comparison.csv", main_rows)
    write_csv(output_dir / "convergence_history.csv", history_rows)

    sensitivity_runs = {}
    sensitivity_rows = []
    for point_name, point in SENSITIVITY_STARTS.items():
        for algorithm in ALGORITHMS:
            run = optimize(HIMMELBLAU, algorithm, point)
            validate_run(run)
            sensitivity_runs[(point_name, algorithm)] = run
            sensitivity_rows.append({"point": point_name, **result_row(run)})
    write_csv(output_dir / "himmelblau_sensitivity.csv", sensitivity_rows)

    runtime_rows = []
    for benchmark in BENCHMARKS:
        for algorithm in ALGORITHMS:
            # Warm-up and samples exclude plotting, CSV writing, and history calls.
            optimize(benchmark, algorithm, benchmark.main_start, record_history=False)
            samples = []
            measured_runs = []
            for _ in range(REPEATS):
                start_time = time.perf_counter()
                measured = optimize(benchmark, algorithm, benchmark.main_start,
                                    record_history=False)
                samples.append(time.perf_counter() - start_time)
                measured_runs.append(measured)
            reference = main_runs[(benchmark.name, algorithm)]
            if any((r.iterations, r.function_evaluations, r.gradient_evaluations,
                    r.status) != (reference.iterations, reference.function_evaluations,
                                  reference.gradient_evaluations, reference.status)
                   for r in measured_runs):
                raise AssertionError("Timed runs differ from main run")
            runtime_rows.append({"function": benchmark.name, "algorithm": algorithm,
                                 "repeats": REPEATS,
                                 "median_runtime_seconds": statistics.median(samples),
                                 "std_runtime_seconds": statistics.stdev(samples),
                                 "iterations": reference.iterations,
                                 "function_evaluations": reference.function_evaluations,
                                 "gradient_evaluations": reference.gradient_evaluations
                                 if algorithm != "Nelder-Mead" else "",
                                 "solver_success": reference.solver_success,
                                 "target_met_1e-8": reference.target_met,
                                 "runtime_samples_seconds": json.dumps(samples)})
        print(f"Timing complete: {benchmark.name}", flush=True)
    write_csv(output_dir / "runtime_results.csv", runtime_rows)
    return main_runs, sensitivity_runs, runtime_rows, validation
