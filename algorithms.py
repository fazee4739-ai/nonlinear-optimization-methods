"""Two manual optimizers and three SciPy optimizers with comparable records."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from functions import Benchmark


GRADIENT_TOLERANCE = 1e-6
MAX_ITERATIONS = 50_000
TARGET_OBJECTIVE = 1e-8
ADAM_LEARNING_RATE = 1e-3
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8
ALGORITHMS = ("GD", "Adam", "CG", "BFGS", "Nelder-Mead")


@dataclass
class Run:
    function: str
    algorithm: str
    start: np.ndarray
    solution: np.ndarray
    objective: float
    iterations: int
    function_evaluations: int
    gradient_evaluations: int
    solver_success: bool
    target_met: bool
    status: int
    message: str
    trajectory: list[np.ndarray]
    objective_history: list[float]
    gradient_norm_history: list[float]
    step_sizes: list[float]
    history_objective_evaluations: int = 0
    history_gradient_evaluations: int = 0


def gradient_descent(benchmark: Benchmark, start: np.ndarray,
                     record_history: bool = True) -> Run:
    """Steepest descent with Armijo backtracking and explicit call accounting."""
    x = np.asarray(start, dtype=float).copy()
    nfev = njev = 0

    def objective(z):
        nonlocal nfev
        nfev += 1
        return benchmark.objective(z)

    def gradient(z):
        nonlocal njev
        njev += 1
        return benchmark.gradient(z)

    f = objective(x)
    g = gradient(x)
    trajectory = [x.copy()] if record_history else []
    history = [f] if record_history else []
    norm = float(np.linalg.norm(g))
    norms = [norm] if record_history else []
    steps = [float("nan")] if record_history else []  # Iteration zero.
    iterations = 0
    status, message = 1, "Maximum iterations reached"

    for _ in range(MAX_ITERATIONS):
        if not np.isfinite(f) or not np.all(np.isfinite(g)):
            status, message = 2, "Non-finite objective or gradient"
            break
        if norm <= GRADIENT_TOLERANCE:
            status, message = 0, "Gradient tolerance reached"
            break

        alpha = 1.0
        slope = -float(np.dot(g, g))
        accepted = False
        while alpha > np.finfo(float).eps:
            trial = x - alpha * g
            trial_f = objective(trial)
            if np.isfinite(trial_f) and trial_f <= f + 1e-4 * alpha * slope:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            status, message = 3, "Armijo line search could not find a representable step"
            break

        x, f = trial, trial_f
        g = gradient(x)
        norm = float(np.linalg.norm(g))
        iterations += 1
        if record_history:
            trajectory.append(x.copy())
            history.append(f)
            norms.append(norm)
            steps.append(alpha)
    else:
        # A final update can satisfy the stopping condition exactly at maxiter.
        if np.isfinite(norm) and norm <= GRADIENT_TOLERANCE:
            status, message = 0, "Gradient tolerance reached"

    return Run(benchmark.name, "GD", np.asarray(start, dtype=float).copy(),
               x.copy(), f, iterations, nfev, njev,
               status == 0, bool(np.isfinite(f) and f <= TARGET_OBJECTIVE),
               status, message, trajectory, history, norms, steps)


def adam(benchmark: Benchmark, start: np.ndarray,
         record_history: bool = True) -> Run:
    """Full-gradient Adam with bias-corrected first and second moments."""
    x = np.asarray(start, dtype=float).copy()
    first_moment = np.zeros_like(x)
    second_moment = np.zeros_like(x)
    nfev = njev = 0

    def objective(z):
        nonlocal nfev
        nfev += 1
        return benchmark.objective(z)

    def gradient(z):
        nonlocal njev
        njev += 1
        return benchmark.gradient(z)

    f = objective(x)
    g = gradient(x)
    norm = float(np.linalg.norm(g))
    trajectory = [x.copy()] if record_history else []
    history = [f] if record_history else []
    norms = [norm] if record_history else []
    steps = [float("nan")] if record_history else []
    iterations = 0
    status, message = 1, "Maximum iterations reached"

    for t in range(1, MAX_ITERATIONS + 1):
        if not np.isfinite(f) or not np.all(np.isfinite(g)):
            status, message = 2, "Non-finite objective or gradient"
            break
        if norm <= GRADIENT_TOLERANCE:
            status, message = 0, "Gradient tolerance reached"
            break

        first_moment = ADAM_BETA1 * first_moment + (1 - ADAM_BETA1) * g
        second_moment = ADAM_BETA2 * second_moment + (1 - ADAM_BETA2) * g**2
        corrected_first = first_moment / (1 - ADAM_BETA1**t)
        corrected_second = second_moment / (1 - ADAM_BETA2**t)
        trial = x - ADAM_LEARNING_RATE * corrected_first / (
            np.sqrt(corrected_second) + ADAM_EPSILON)
        if not np.all(np.isfinite(trial)):
            status, message = 2, "Non-finite Adam update"
            break
        trial_f = objective(trial)
        if not np.isfinite(trial_f):
            status, message = 2, "Non-finite objective after Adam update"
            break
        trial_g = gradient(trial)
        if not np.all(np.isfinite(trial_g)):
            status, message = 2, "Non-finite gradient after Adam update"
            break

        step_norm = float(np.linalg.norm(trial - x))
        x, f, g = trial, trial_f, trial_g
        norm = float(np.linalg.norm(g))
        iterations = t
        if record_history:
            trajectory.append(x.copy())
            history.append(f)
            norms.append(norm)
            steps.append(step_norm)
    else:
        if norm <= GRADIENT_TOLERANCE:
            status, message = 0, "Gradient tolerance reached"

    return Run(benchmark.name, "Adam", np.asarray(start, dtype=float).copy(),
               x.copy(), f, iterations, nfev, njev,
               status == 0, bool(np.isfinite(f) and f <= TARGET_OBJECTIVE),
               status, message, trajectory, history, norms, steps)


def scipy_optimizer(benchmark: Benchmark, algorithm: str, start: np.ndarray,
                    record_history: bool = True) -> Run:
    trajectory = [np.asarray(start, dtype=float).copy()] if record_history else []

    def callback(x):
        trajectory.append(np.asarray(x, dtype=float).copy())

    if algorithm == "Nelder-Mead":
        options = {"xatol": 1e-8, "fatol": 1e-12,
                   "maxiter": MAX_ITERATIONS, "adaptive": True}
        result = minimize(benchmark.objective, start, method=algorithm,
                          callback=callback if record_history else None, options=options)
        njev = 0
    elif algorithm in ("CG", "BFGS"):
        options = {"gtol": GRADIENT_TOLERANCE, "maxiter": MAX_ITERATIONS}
        result = minimize(benchmark.objective, start, method=algorithm,
                          jac=benchmark.gradient,
                          callback=callback if record_history else None,
                          options=options)
        njev = int(result.njev)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    # A callback is normally called at each completed iteration. Preserve the
    # returned endpoint even if SciPy terminates without a final callback.
    if record_history:
        if not np.array_equal(trajectory[-1], result.x):
            trajectory.append(np.asarray(result.x, dtype=float).copy())
        # These calls happen AFTER minimize and are excluded from nfev/njev.
        history = [benchmark.objective(x) for x in trajectory]
        if algorithm == "Nelder-Mead":
            norms = [float("nan")] * len(trajectory)
        else:
            norms = [float(np.linalg.norm(benchmark.gradient(x))) for x in trajectory]
        steps = [float("nan")] + [float(np.linalg.norm(b - a))
                                    for a, b in zip(trajectory, trajectory[1:])]
    else:
        history, norms, steps = [], [], []
    final_f = float(result.fun)
    return Run(benchmark.name, algorithm, np.asarray(start, dtype=float).copy(),
               np.asarray(result.x, dtype=float).copy(), final_f,
               int(result.nit), int(result.nfev), njev, bool(result.success),
               bool(np.isfinite(final_f) and final_f <= TARGET_OBJECTIVE),
               int(result.status), str(result.message), trajectory,
               history, norms, steps, len(history),
               len(norms) if algorithm != "Nelder-Mead" else 0)


def optimize(benchmark: Benchmark, algorithm: str, start,
             record_history: bool = True) -> Run:
    x0 = np.asarray(start, dtype=float)
    if x0.shape != (2,) or not np.all(np.isfinite(x0)):
        raise ValueError("Initial point must be a finite two-dimensional vector")
    if algorithm == "GD":
        return gradient_descent(benchmark, x0, record_history)
    if algorithm == "Adam":
        return adam(benchmark, x0, record_history)
    return scipy_optimizer(benchmark, algorithm, x0, record_history)
