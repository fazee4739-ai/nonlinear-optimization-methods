# A Comparative Study of Numerical Methods for Unconstrained Nonlinear Optimization

This reproducible Python project compares gradient descent (GD), Adam,
nonlinear conjugate gradient (CG), BFGS, and Nelder-Mead (NM) on two unconstrained
two-dimensional functions. It runs convergence, sensitivity to initial points,
and computational efficiency experiments, then writes CSV data and 240 DPI PNG
figures. The academic report is outside this project.

## Benchmark functions

**Rosenbrock:**

\[
f(x,y)=(1-x)^2+100(y-x^2)^2,\qquad (x^*,y^*)=(1,1).
\]

Its analytical gradient is
\(\nabla f=(2(x-1)-400x(y-x^2),\;200(y-x^2))\).
The main experiment starts at \((-1.2,1.0)\).

**Himmelblau:**

\[
f(x,y)=(x^2+y-11)^2+(x+y^2-7)^2.
\]

With \(a=x^2+y-11\) and \(b=x+y^2-7\), its analytical gradient is
\(\nabla f=(4xa+2b,\;2a+4yb)\). Its four global minima are approximately
\((3,2)\), \((-2.8051,3.1313)\), \((-3.7793,-3.2832)\), and
\((3.5844,-1.8481)\), each with objective zero. The main experiment starts
at \((0,0)\). The source uses more precise minima coordinates for validation.

## Algorithms and settings

| Method | Implementation | Stopping settings |
|---|---|---|
| GD | Manual NumPy steepest descent with Armijo backtracking | Initial step 1.0, backtracking factor 0.5, Armijo constant 1e-4, gradient norm at most 1e-6, maximum 50,000 iterations |
| Adam | Manual NumPy implementation with bias-corrected first and second moments; full analytical gradient | Learning rate 0.001, beta1 0.9, beta2 0.999, epsilon 1e-8, gradient norm at most 1e-6, maximum 50,000 iterations |
| CG | `scipy.optimize.minimize(method="CG")`, analytical `jac` | `gtol=1e-6`, `maxiter=50000` |
| BFGS | `scipy.optimize.minimize(method="BFGS")`, analytical `jac` | `gtol=1e-6`, `maxiter=50000` |
| NM | `scipy.optimize.minimize(method="Nelder-Mead")`, no gradient | `xatol=1e-8`, `fatol=1e-12`, `maxiter=50000`, `adaptive=True` |

Adam follows [Kingma and Ba's algorithm](https://arxiv.org/abs/1412.6980)
with its common default parameters. These benchmarks are deterministic, so
Adam uses the exact full gradient at every iteration rather than mini-batches.
No line search or monotonic-decrease rule is imposed on Adam.

The target accuracy flag is `final_objective <= 1e-8`. It is **separate**
from each solver's own success flag. A solver failure is retained in the CSV
and marked in the convergence legend. For GD and Adam, solver success means
their gradient norm stopping test was reached.

## Experiments

1. **Convergence:** all five methods from each function's main starting point.
   Each plot shows the objective at iteration zero and every completed
   iteration. The y-axis is logarithmic, with values below 1e-16 shown at
   1e-16; the actual values remain in CSV. The x-axis uses a symmetric
   logarithmic scale so iteration zero is visible. For runs with at most 200
   iterations, only the displayed line is lightly smoothed in plot coordinates;
   point markers represent raw iteration values, with some omitted on long
   histories to avoid overlap. CSV histories remain unmodified.
2. **Initial-point sensitivity:** all five methods on Himmelblau from
   P1 `(-1.5, 1.5)`, P2 `(0, 0)`, P3 `(2, 2)`, P4 `(-3, -1)`, and
   P5 `(0.75, -2.6)`. The contour figure shows starts, trajectories, final
   solutions, and all known global minima.
3. **Efficiency:** one untimed warm-up and 20 timed runs per function and
   algorithm using `time.perf_counter()`. `runtime_results.csv` gives the
   median and sample standard deviation in seconds, plus every raw timing
   sample. Timed calls omit callback history construction, plotting, and file
   writing. Runtime is machine dependent; iterations and evaluation counts
   are also reported.

For SciPy methods, `function_evaluations` and `gradient_evaluations` are
SciPy's `nfev` and `njev`. Objective and gradient calls made *after* the
solver finishes to build convergence histories are recorded separately as
`history_objective_evaluations` and `history_gradient_evaluations`.
For GD, line-search trial evaluations count toward function evaluations.
For Adam, one initial and one post-update objective and gradient evaluation
are counted for every completed step. Its learning rate is fixed at 0.001;
the stored `step_size` is the Euclidean length of the actual update.
NM uses no gradient, so its gradient-evaluation CSV field is blank.
`convergence_history.csv` leaves undefined values blank: iteration zero has
no step, and NM has no gradient norm. For SciPy methods, `step_size` is the
distance between consecutive callback points; for GD it is the Armijo step
coefficient.

## Installation and reproduction

Use Python 3.10 or newer. Install the packages listed in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python main.py
```

Run these commands from the `nonlinear_optimization` folder. `python main.py`
performs gradient checks against centered finite differences, verifies the
known minima, validates all optimization records, reruns all experiments, and
overwrites the files in `results/`. The run takes longer on Rosenbrock GD and
Adam because they require many iterations. GD's Armijo line search also makes
many function calls. `results/environment.json`
records the Python and package versions and available hardware information
for the machine that generated the data. Repeated runs may produce different
wall-clock timings, even though deterministic solver outcomes should agree.

## Output files

| File in `results/` | Contents |
|---|---|
| `main_comparison.csv` | Ten main runs, final points and values, iteration and solver evaluation counts, solver success and target accuracy |
| `himmelblau_sensitivity.csv` | Twenty-five starting-point runs with the same result fields |
| `runtime_results.csv` | Ten timing groups, 20 raw samples each, median and sample standard deviation |
| `convergence_history.csv` | Iteration-level points, objective values, gradient norms where applicable, and steps |
| `validation.json` | Maximum gradient finite-difference errors and objective values at known minima |
| `environment.json` | Python, NumPy, SciPy, Matplotlib, platform, and available hardware data |
| `rosenbrock_convergence_v3.png`, `himmelblau_convergence_v3.png` | Five-method objective histories |
| `himmelblau_contour_sensitivity_p4_-3_-1.png` | Contours, starts, trajectories, known and obtained minima |
| `runtime_comparison.png` | Median runtime comparison in milliseconds |
| `iteration_comparison.png` | Iteration count comparison |
| `function_evaluation_comparison.png` | Solver function-evaluation comparison |

All comparison bar figures use logarithmic y-axes so both functions and all
five methods remain readable on the same chart. The CSVs contain the unscaled
counts and runtimes.

## Literature sources

`references.bib` contains 12 verified papers covering the five methods,
convergence qualifications, and benchmark comparison practice.
`literature_review_sources.md` explains how each paper relates to this
experiment and flags theoretical claims that require careful assumptions.
