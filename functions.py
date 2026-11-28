"""Two unconstrained benchmark objectives and their analytical gradients."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


Vector = np.ndarray


def rosenbrock(x: Vector) -> float:
    x0, x1 = x
    return float((1.0 - x0) ** 2 + 100.0 * (x1 - x0**2) ** 2)


def rosenbrock_grad(x: Vector) -> Vector:
    x0, x1 = x
    return np.array([2.0 * (x0 - 1.0) - 400.0 * x0 * (x1 - x0**2),
                     200.0 * (x1 - x0**2)], dtype=float)


def himmelblau(x: Vector) -> float:
    x0, x1 = x
    a = x0**2 + x1 - 11.0
    b = x0 + x1**2 - 7.0
    return float(a**2 + b**2)


def himmelblau_grad(x: Vector) -> Vector:
    x0, x1 = x
    a = x0**2 + x1 - 11.0
    b = x0 + x1**2 - 7.0
    return np.array([4.0 * x0 * a + 2.0 * b,
                     2.0 * a + 4.0 * x1 * b], dtype=float)


@dataclass(frozen=True)
class Benchmark:
    name: str
    objective: Callable[[Vector], float]
    gradient: Callable[[Vector], Vector]
    main_start: tuple[float, float]
    minima: tuple[tuple[float, float], ...]


ROSENBROCK = Benchmark(
    "Rosenbrock", rosenbrock, rosenbrock_grad, (-1.2, 1.0), ((1.0, 1.0),)
)
HIMMELBLAU = Benchmark(
    "Himmelblau", himmelblau, himmelblau_grad, (0.0, 0.0),
    ((3.0, 2.0), (-2.805118086952745, 3.131312518250573),
     (-3.779310253377747, -3.283185991286170),
     (3.584428340330492, -1.848126526964403)),
)
BENCHMARKS = (ROSENBROCK, HIMMELBLAU)
